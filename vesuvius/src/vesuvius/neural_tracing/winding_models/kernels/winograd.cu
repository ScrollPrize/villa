// Atlas F(2x2x2, 3x3x3), NDHWC. FP32 transform arithmetic, BF16 tensor-core operands.
#include <cuda_runtime.h>
#include <cuda_bf16.h>

using Pair = __nv_bfloat162;
using U = unsigned;
// C and O are input and output widths, S is the cube side and R is dilation.
// Each warp owns one transformed (y, x) position across the four depth terms.
// The 64 KiB exchange area is also used for the inverse transform. Two
// additional buffers stage alternating 4x10x10 patches of 16 BF16 channels.
constexpr int patch_pairs = 4 * 10 * 10 * 8;
constexpr int exchange_bytes = 65536;
constexpr int pipeline_bytes = exchange_bytes + 2 * patch_pairs * sizeof(Pair);

#define DEV __device__ __forceinline__
#define UNROLL _Pragma("unroll")

// B^T: input patch -> Winograd coordinates
template<typename T> DEV void input(T &a, T &b, T &c, T &d) {
    T x = a-c, y = b+c, z = c-b, t = b-d;
    a = x;
    b = y;
    c = z;
    d = t;
}

// A^T: transformed products -> two outputs
template<typename T> DEV void inverse(T &a, T &b, T c, T d) {
    a = (a + b) + c;
    b = (b - c) - d;
}

template<typename T> DEV void plane(T (&v)[4][4]) {
    UNROLL for (int i = 0; i < 4; ++i) input(v[i][0], v[i][1], v[i][2], v[i][3]);
    UNROLL for (int i = 0; i < 4; ++i) input(v[0][i], v[1][i], v[2][i], v[3][i]);
}

DEV unsigned long long bits(float2 x) {
    unsigned long long v;
    memcpy(&v, &x, sizeof(v));
    return v;
}

DEV float2 pair_of(unsigned long long x) {
    float2 v;
    memcpy(&v, &x, sizeof(v));
    return v;
}

DEV float2 operator+(float2 a, float2 b) {
    unsigned long long r;
    asm("add.f32x2 %0, %1, %2;" : "=l"(r) : "l"(bits(a)), "l"(bits(b)));
    return pair_of(r);
}

DEV float2 operator-(float2 a, float2 b) {
    unsigned long long r;
    asm("sub.f32x2 %0, %1, %2;" : "=l"(r) : "l"(bits(a)), "l"(bits(b)));
    return pair_of(r);
}

DEV U pack(float2 a) {
    U r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a.x), "f"(a.y));
    return r;
}

DEV void dot(float* c, U* a, U b0, U b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Each block produces 16 tiles, 32 channels. Each warp owns one (y, x)
// transform coordinate and holds all four z coordinates in its accumulators.
// No transformed volume goes through global memory. Shared slots are pairs.
// Dilation corresponds to R^3 independent subgrids. Fold their indices into z.
template<int S, int R> DEV int voxel(int z, int y, int x) {
    int grid = z/(S/R);
    return (((z%(S/R))*R+grid/(R*R))*S+y*R+grid/R%R)*S+x*R+grid%R;
}

// Each block covers a 2x8x8 output region. Stage the 4x10x10 unique halo.
// Interleave even and odd columns in separate runs to avoid shared bank clashes.
DEV int patch_index(int z, int y, int x) {
    return ((z*10+y)*10+(x&1)*5+x/2)*8;
}

template<int C, int S, int R>
DEV void fetch(Pair* patch, const Pair* x, int front, int top, int left, int k) {
    const int side = S/R, start = front/side*side;
    UNROLL for (int it = 0; it < 2; ++it) {
        int t = threadIdx.x+it*512;
        if (t < 800) {
            int z = t/200, y = t/20%10, u = t/2%10;
            int gz = front+z-1, gy = top+y-1, gx = left+u-1;
            bool valid = unsigned(gz-start) < side && unsigned(gy) < side && unsigned(gx) < side;
            int off = voxel<S, R>(gz, gy, gx)*(C/2)+k/2+(t&1)*4;
            U ptr = __cvta_generic_to_shared(patch+patch_index(z, y, u)+(t&1)*4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                :: "r"(ptr), "l"(valid ? x + off : x), "r"(valid ? 16 : 0):"memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

DEV int slot(int t, int p) { return t*8+(p^((t&2)<<1)); }

DEV int outslot(int t, int p) { return t*16+(p^((t&3)<<2)); }

template<int C, int O, int S, int R>
__global__ void __launch_bounds__(512) winograd_conv(const Pair* __restrict__ X, const uint2* __restrict__ W, Pair* __restrict__ Y) {
    extern __shared__ float2 sm[];
    constexpr int D = S/R, H = S/R, L = S/R;
    int tid = threadIdx.x, warp = tid/32, lane = tid%32;
    int piece = blockIdx.x/(O/32), oc = blockIdx.x%(O/32)*32;
    int left = piece%(L/8)*8, top = piece/(L/8)%(H/8)*8, front = piece/(L/8)/(H/8)*2;
    int t = tid/8%16;
    float acc[4][4][4] = {};
    Pair* px = reinterpret_cast<Pair*>(sm + exchange_bytes/sizeof(float2));
    if constexpr (C != 32) fetch<C, S, R>(px, X, front, top, left, 0);
#pragma unroll 1
    for (int k = 0; k < C; k += 16) {
        uint2 weights[4][4];
        float2 a[4][4];
        if constexpr (C == 32) {
            // Only two K strips. Pipeline registers spill on SM120 at this width.
            int z = front + tid/128 - 1, y = top + (t/4)*2 - 1, x = left + (t%4)*2 - 1;
            int startZ = front / D * D;
            bool interior = front > startZ && front+2 < startZ+D && top > 0 && top+8 < H
                            && left > 0 && left+8 < L;
            UNROLL for (int i = 0; i < 4; ++i) {
                UNROLL for (int j = 0; j < 4; ++j) {
                    bool ok = interior || (unsigned(z-startZ) < D && unsigned(y+i) < H && unsigned(x+j) < L);
                    int off = voxel<S, R>(z, y+i, x+j) * (C/2) + k/2 + tid%8;
                    a[i][j] = ok ? __bfloat1622float2(X[off]) : make_float2(0, 0);
                }
            }
            if (k) __syncthreads();
        } else {
            // Load half the filter before the exchange, and the rest after
            // the planar transform to limit simultaneously live registers.
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            UNROLL for (int i = 0; i < 2; ++i)
                UNROLL for (int j = 0; j < 4; ++j) weights[i][j] = W[(((k+warp)*4+i)*(O/8)+oc/8+j)*32+lane];
            __syncthreads();
            Pair* buf = px+((k/16)%2)*patch_pairs;
            UNROLL for (int i = 0; i < 4; ++i) {
                UNROLL for (int j = 0; j < 4; ++j) {
                    int off = patch_index(tid/128, (t/4)*2+i, (t%4)*2+j)+tid%8;
                    a[i][j] = __bfloat1622float2(buf[off]);
                }
            }

            if (k+16 < C) fetch<C, S, R>(px+(1-k/16%2)*patch_pairs, X, front, top, left, k+16);
        }
        plane(a);
        UNROLL for (int i = 0; i < 4; ++i) {
            UNROLL for (int j = 0; j < 4; ++j) {
                int off = ((i*4+j)*4+tid/128)*128+slot(t, tid%8);
                sm[off] = a[i][j];
            }
        }
        if constexpr (C != 32) {
            UNROLL for (int i = 2; i < 4; ++i)
                UNROLL for (int j = 0; j < 4; ++j) weights[i][j] = W[(((k+warp)*4+i)*(O/8)+oc/8+j)*32+lane];
        }
        __syncthreads();
        U A[4][4];
        UNROLL for (int q = 0; q < 4; ++q) {
            int r = lane/4+(q%2)*8, p = lane%4+(q/2)*4;
            float2 v[4];
            UNROLL for (int i = 0; i < 4; ++i) {
                int off = (warp*4+i)*128+slot(r, p);
                v[i] = sm[off];
            }
            input(v[0], v[1], v[2], v[3]);
            UNROLL for (int i = 0; i < 4; ++i) A[i][q] = pack(v[i]);
        }
        UNROLL for (int i = 0; i < 4; ++i) {
            UNROLL for (int j = 0; j < 4; ++j) {
                uint2 b = C == 32 ? W[(((k+warp)*4+i)*(O/8)+oc/8+j)*32+lane] : weights[i][j];
                dot(acc[i][j], A[i], b.x, b.y);
            }
        }
    }
    __syncthreads();
    UNROLL for (int j = 0; j < 4; ++j) {
        UNROLL for (int i = 0; i < 4; ++i)
            inverse(acc[0][j][i], acc[1][j][i], acc[2][j][i], acc[3][j][i]);
        UNROLL for (int q = 0; q < 2; ++q) {
            UNROLL for (int r = 0; r < 2; ++r) {
                int off = (warp*2+q)*256+outslot(lane/4+8*r, j*4+lane%4);
                sm[off] = make_float2(acc[q][j][2*r], acc[q][j][2*r+1]);
            }
        }
    }
    __syncthreads();
    t = tid/16%16;
    float2 v[4][4];
    UNROLL for (int i = 0; i < 4; ++i) {
        UNROLL for (int j = 0; j < 4; ++j)
            v[i][j] = sm[((i*4+j)*2+tid/256)*256+outslot(t, tid%16)];
        inverse(v[i][0], v[i][1], v[i][2], v[i][3]);
    }
    UNROLL for (int j = 0; j < 2; ++j) {
        inverse(v[0][j], v[1][j], v[2][j], v[3][j]);
        UNROLL for (int i = 0; i < 2; ++i) {
            int off = voxel<S, R>(front+tid/256, top+t/4*2+i, left+t%4*2+j)*(O/2)+oc/2+tid%16;
            Y[off] = __float22bfloat162_rn(v[i][j]);
        }
    }
}

DEV U plus2(U x, U y) {
    U r;
    asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(y));
    return r;
}

DEV U sub2(U x, U y) {
    U r;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(y));
    return r;
}

// A maps a pair of output gradients into four product gradients.
DEV void expand(float2 &a, float2 &b, float2 &c, float2 &d) {
    d = make_float2(-b.x, -b.y);
    c = a-b;
    b = a+b;
}

// Transpose 16 tiles x 16 channels from shared to a 16 x 16 MMA operand.
DEV int trans_slot(int t, int pair) { return t*8+(pair^(t&4)); }

DEV void transpose16(U (&regs)[4], Pair* sm, int lane) {
    U address = __cvta_generic_to_shared(sm+trans_slot(lane%8+lane/16*8, (lane/8%2)*4));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
           : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3]) : "r"(address) : "memory");
}

template<int C, int O, int S, int R>
__global__ void __launch_bounds__(512) winograd_wgrad(const Pair* __restrict__ X, const Pair* __restrict__ G,
        float2* __restrict__ partial, int pieces) {
    extern __shared__ float2 sm[];
    Pair* xs = reinterpret_cast<Pair*>(sm);
    Pair* gs = xs + exchange_bytes / (2 * sizeof(Pair));
    constexpr int H = S/R, L = S/R;
    int tid = threadIdx.x, warp = tid/32, lane = tid%32;
    int ci = blockIdx.y*16, co = blockIdx.z*32;
    float acc[4][4][4] = {};
    Pair* px = xs + exchange_bytes/sizeof(Pair);
    auto get = [&](int piece, Pair* buf) {
        int left = piece%(L/8)*8, top = piece/(L/8)%(H/8)*8, front = piece/(L/8)/(H/8)*2;
        fetch<C, S, R>(buf, X, front, top, left, ci);
    };
    get(blockIdx.x, px);
    Pair* buf = px;
    Pair* next = px+patch_pairs;
    // Split K across blocks. One iteration consumes 16 tiles in a 2x8x8 region.
#pragma unroll 1
    for (int piece = blockIdx.x; piece < pieces; piece += gridDim.x) {
        int left = piece%(L/8)*8, top = piece/(L/8)%(H/8)*8, front = piece/(L/8)/(H/8)*2;
        int t = tid/8%16;
        Pair gg[2][2];
        int gt = tid/16%16;
        UNROLL for (int i = 0; i < 2; ++i)
            UNROLL for (int j = 0; j < 2; ++j) {
                int off = voxel<S, R>(front+tid/256, top+gt/4*2+i, left+gt%4*2+j)*(O/2)+co/2+tid%16;
                gg[i][j] = G[off];
            }
        float2 v[4][4];
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        UNROLL for (int i = 0; i < 4; ++i) {
            UNROLL for (int j = 0; j < 4; ++j) {
                int off = patch_index(tid/128, (t/4)*2+i, (t%4)*2+j)+tid%8;
                v[i][j] = __bfloat1622float2(buf[off]);
            }
        }
        plane(v);
        UNROLL for (int i = 0; i < 4; ++i)
            UNROLL for (int j = 0; j < 4; ++j)
                xs[((i*4+j)*4+tid/128)*128+trans_slot(t, tid%8)] = __float22bfloat162_rn(v[i][j]);
        t = tid/16%16;
        UNROLL for (int i = 0; i < 2; ++i) {
            UNROLL for (int j = 0; j < 2; ++j) {
                v[i][j] = __bfloat1622float2(gg[i][j]);
            }
            expand(v[i][0], v[i][1], v[i][2], v[i][3]);
        }
        UNROLL for (int j = 0; j < 4; ++j) {
            expand(v[0][j], v[1][j], v[2][j], v[3][j]);
            UNROLL for (int i = 0; i < 4; ++i)
                gs[((i*4+j)*4+tid/256*2+tid/8%2)*128+trans_slot(t, tid%8)] = __float22bfloat162_rn(v[i][j]);
        }
        if (piece+gridDim.x < pieces) get(piece+gridDim.x, next);
        Pair* tmp = buf;
        buf = next;
        next = tmp;
        __syncthreads();
        // The shared operands are already BF16. One packed add or subtract
        // produces the same rounding point as packing each depth term.
        U a[4][4];
        UNROLL for (int i = 0; i < 4; ++i) transpose16(a[i], xs+(warp*4+i)*128, lane);
        UNROLL for (int j = 0; j < 4; ++j) {
            U x = a[0][j], y = a[1][j], u = a[2][j], v = a[3][j];
            a[0][j] = sub2(x, u); a[1][j] = plus2(y, u);
            a[2][j] = sub2(u, y); a[3][j] = sub2(y, v);
        }
        UNROLL for (int group = 0; group < 2; ++group) {
            U b[4][4];
            UNROLL for (int i = 0; i < 2; ++i) transpose16(b[i], gs+(warp*4+i*2+group)*128, lane);
            UNROLL for (int j = 0; j < 4; ++j) {
                U u = b[0][j], v1 = b[1][j];
                b[3][j] = v1^0x80008000U;
                b[1][j] = plus2(u, v1); b[2][j] = sub2(u, v1);
            }
            UNROLL for (int i = 0; i < 4; ++i) {
                UNROLL for (int j = 0; j < 2; ++j)
                    dot(acc[i][2*group+j], a[i], b[i][j], b[i][j+2]);
            }
        }
    }
    UNROLL for (int i = 0; i < 4; ++i) {
        UNROLL for (int j = 0; j < 4; ++j) {
            UNROLL for (int r = 0; r < 2; ++r) {
                int offset = (((blockIdx.x*64+i*16+warp)*C+ci+lane/4+r*8)*(O/2)+co/2+j*4+lane%4);
                partial[offset] = make_float2(acc[i][j][r*2], acc[i][j][r*2+1]);
            }
        }
    }
}

// winograd.py instantiates only measured specializations. For dX the caller
// transposes the channels and reverses the spatial axes of the filter.
template<int S, int C, int O, int R>
int run(cudaStream_t stream, int splits, const void* x, const void* w, void* out) {
    static_assert(S % (8*R) == 0 && C % 16 == 0 && O % 32 == 0);
    constexpr int pieces = S*S*S / 128;
    if (splits == 0) {
        constexpr int bytes = C == 32 ? exchange_bytes : pipeline_bytes;
        auto status = cudaFuncSetAttribute(winograd_conv<C,O,S,R>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (status != cudaSuccess) return status;
        winograd_conv<C,O,S,R><<<pieces*(O/32), 512, bytes, stream>>>(
            static_cast<const Pair*>(x), static_cast<const uint2*>(w), static_cast<Pair*>(out));
    } else {
        auto status = cudaFuncSetAttribute(winograd_wgrad<C,O,S,R>, cudaFuncAttributeMaxDynamicSharedMemorySize, pipeline_bytes);
        if (status != cudaSuccess) return status;
        winograd_wgrad<C,O,S,R><<<dim3(splits, C/16, O/32), 512, pipeline_bytes, stream>>>(
            static_cast<const Pair*>(x), static_cast<const Pair*>(w), static_cast<float2*>(out), pieces);
    }
    return cudaGetLastError();
}

#define SPECIALIZE(S, C, O, R) \
    extern "C" int conv_##S##_##C##_##O##_##R( \
            cudaStream_t stream, int splits, const void* x, const void* w, void* out) { \
        return run<S,C,O,R>(stream, splits, x, w, out); \
    }

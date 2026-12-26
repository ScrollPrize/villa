#pragma once
// An allocator whose resize leaves new values as they come instead of zeroing them (one thread's pass over all the
// memory): for arrays of plain values every one of which is written after (WindingSection's output of the flattening).
#include <memory>
#include <new>
#include <utility>

namespace vc::geometry {

template<class T> struct LeftAsIs : std::allocator<T> {
    template<class U> struct rebind { using other = LeftAsIs<U>; };
    LeftAsIs() = default;
    template<class U> LeftAsIs(const LeftAsIs<U>&) noexcept {}
    template<class U> void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }
    template<class U, class... A> void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
};

}  // namespace vc::geometry

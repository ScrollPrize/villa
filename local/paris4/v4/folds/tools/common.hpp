// Shared helpers of the fold tools.
#pragma once
#include "vc/fiber_tracer/FiberStripStore.hpp"
#include <vc_reader/array.hpp>
#include <vc_reader/zarr.hpp>
#include <opencv2/imgproc.hpp>
#include <tiffio.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

inline double secs(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

inline std::string uuidText(const vc::objects::StripFiberUuid& u)
{
    char s[37];
    std::snprintf(s, sizeof s, "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", u[0], u[1], u[2],
                  u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
    return s;
}

// multi-page 8-bit grey TIFF, each page named (PageName tag: GIMP layer names), compression per page
// (COMPRESSION_JPEG at quality 90, COMPRESSION_LZW, ...)
inline void writeLayers(const std::string& path, const std::vector<cv::Mat>& pages, const std::vector<std::string>& names,
                        const std::vector<int>& compression)
{
    TIFF* t = TIFFOpen(path.c_str(), "w");
    if (!t) throw std::runtime_error("cannot write " + path);
    for (std::size_t i = 0; i < pages.size(); ++i) {
        const cv::Mat& g = pages[i];
        if (g.type() != CV_8U || !g.isContinuous()) throw std::runtime_error("writeLayers: pages must be 8-bit grey");
        TIFFSetField(t, TIFFTAG_IMAGEWIDTH, g.cols);
        TIFFSetField(t, TIFFTAG_IMAGELENGTH, g.rows);
        TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 1);
        TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 8);
        TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
        TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
        TIFFSetField(t, TIFFTAG_COMPRESSION, compression[i]);
        if (compression[i] == COMPRESSION_JPEG) TIFFSetField(t, TIFFTAG_JPEGQUALITY, 90);
        TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, 64);
        TIFFSetField(t, TIFFTAG_SUBFILETYPE, FILETYPE_PAGE);
        TIFFSetField(t, TIFFTAG_PAGENUMBER, std::uint16_t(i), std::uint16_t(pages.size()));
        TIFFSetField(t, TIFFTAG_PAGENAME, names[i].c_str());
        for (int r = 0; r < g.rows; ++r)
            if (TIFFWriteScanline(t, const_cast<std::uint8_t*>(g.ptr(r)), r, 0) < 0)
                throw std::runtime_error("cannot write " + path);
        TIFFWriteDirectory(t);
    }
    TIFFClose(t);
}

// One named page of a TIFF (PageName tag) as 8-bit grey (first channel); empty if there is no such page.
inline cv::Mat readLayer(const std::string& path, const std::string& name)
{
    TIFF* t = TIFFOpen(path.c_str(), "r");
    if (!t) throw std::runtime_error("cannot read " + path);
    cv::Mat out;
    do {
        char* pn = nullptr;
        if (!TIFFGetField(t, TIFFTAG_PAGENAME, &pn) || !pn || name != pn) continue;
        std::uint32_t w = 0, h = 0;
        TIFFGetField(t, TIFFTAG_IMAGEWIDTH, &w);
        TIFFGetField(t, TIFFTAG_IMAGELENGTH, &h);
        std::vector<std::uint32_t> rgba(std::size_t(w) * h);
        if (!TIFFReadRGBAImageOriented(t, w, h, rgba.data(), ORIENTATION_TOPLEFT, 0))
            throw std::runtime_error("cannot decode page " + name + " of " + path);
        out = cv::Mat(int(h), int(w), CV_8U);
        for (std::size_t i = 0; i < rgba.size(); ++i) out.data[i] = std::uint8_t(TIFFGetR(rgba[i]));
        break;
    } while (TIFFReadDirectory(t));
    TIFFClose(t);
    return out;
}

// CT on a plane: pixel (col, row) at origin + col * px * u + row * px * v (level-0 voxels), linear from the level
// whose voxels are px level-0 voxels; outside the volume 0.
inline cv::Mat sampleCtPlane(vcr::zarr::OpenedArray& ct, double px, const cv::Vec3d& origin, const cv::Vec3d& u,
                             const cv::Vec3d& v, int cols, int rows)
{
    cv::Mat raw(rows, cols, CV_32F);
    constexpr int B = 256;
    for (int r0 = 0; r0 < rows; r0 += B) {
        const int nr = std::min(B, rows - r0);
        std::vector<double> zyx(std::size_t(nr) * cols * 3);
        for (int r = 0; r < nr; ++r)
            for (int col = 0; col < cols; ++col) {
                const cv::Vec3d X = origin + (col * px) * u + ((r0 + r) * px) * v;
                double* q = &zyx[(std::size_t(r) * cols + col) * 3];
                bool in = true;
                for (int a = 0; a < 3; ++a) in &= X[a] >= 0 && X[a] < double(ct.meta.shape[2 - a]) * px;
                for (int a = 0; a < 3; ++a) q[a] = in ? X[2 - a] / px : -1e9;  // outside: fill (0)
            }
        ct.array->sample_linear(zyx.data(), std::size_t(nr) * cols, ct.meta.type, false, raw.ptr<float>(r0));
    }
    return raw;
}

// p1 / p99 of the nonzero CT (every 7th pixel)
inline std::pair<double, double> ctRange(const cv::Mat& raw)
{
    std::vector<float> nz;
    for (std::size_t i = 0; i < raw.total(); i += 7)
        if (raw.ptr<float>()[i] > 0) nz.push_back(raw.ptr<float>()[i]);
    if (nz.empty()) throw std::runtime_error("no CT on the plane");
    std::sort(nz.begin(), nz.end());
    return {nz[nz.size() / 100], nz[nz.size() * 99 / 100]};
}

// 8-bit CT, p1..p99 stretched, 0 where there is no CT
inline cv::Mat ctGray(const cv::Mat& raw, std::pair<double, double> range)
{
    cv::Mat g(raw.rows, raw.cols, CV_8U);
    for (std::size_t i = 0; i < raw.total(); ++i)
        g.data[i] = cv::saturate_cast<std::uint8_t>((raw.ptr<float>()[i] - range.first) /
                                                    std::max(1., range.second - range.first) * 255.);
    g.setTo(0, raw <= 0);
    return g;
}

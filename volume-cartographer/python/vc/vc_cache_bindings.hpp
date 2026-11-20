#pragma once

#include "vc/core/util/VolumeCaches.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <cstddef>
#include <optional>
#include <string>

// configure_caches for a vc extension module: the one memory budget and remote
// cache root every dataset this process opens is linked to.
inline void bindCacheConfiguration(nanobind::module_& m)
{
    namespace nb = nanobind;
    using namespace nb::literals;
    m.def("configure_caches",
          [](std::optional<std::size_t> memoryBytes, std::optional<double> memoryAvailableFraction,
             const std::optional<std::string>& remoteCacheRoot) {
              vc::ProcessCacheSettings settings;
              settings.memoryBytes = memoryBytes;
              settings.memoryAvailableFraction = memoryAvailableFraction;
              if (remoteCacheRoot) settings.remoteCacheRoot = *remoteCacheRoot;
              vc::VolumeCaches::configureProcess(settings);
          },
          "memory_bytes"_a = nb::none(), "memory_available_fraction"_a = nb::none(),
          "remote_cache_root"_a = nb::none(),
          "Set the caches every dataset opened by this process shares: the decoded-chunk memory "
          "budget (bytes, or a fraction of available memory) and the remote disk cache root. "
          "Call it once, before the first read; another budget or root afterwards raises.");
}

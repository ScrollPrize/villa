#pragma once
// The loopback HTTP server of the tests lives with vc_reader, whose tests use
// it too; volume-cartographer's tests name it vc::test::LoopbackHttpServer.
#include "../../../../vc_reader/tests/support/LoopbackHttpServer.hpp"

namespace vc::test {
using vcr::test::LoopbackHttpServer;
}

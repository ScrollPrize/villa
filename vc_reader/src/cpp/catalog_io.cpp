#include "catalog_io.hpp"
#include "vc_reader/catalog.hpp"
#include "http.hpp"
#include "atomic_file.hpp"
#include "utf8_path.hpp"
#include <zlib.h>
#include <cstdlib>
#include <fstream>
#include <chrono>
#include <mutex>
#include <sstream>
#include <thread>
namespace vcr::catalog {
std::filesystem::path defaultCatalogCacheDir() {
    const auto env=[](const char* name){const char* v=std::getenv(name);return std::string(v?v:"");};
    if(const auto dir=env("VC_READER_CACHE_DIR");!dir.empty())return dir;
    if(const auto xdg=env("XDG_CACHE_HOME");!xdg.empty())return std::filesystem::path(xdg)/"vc_reader";
    return std::filesystem::path(env("HOME"))/".cache"/"vc_reader";
}
std::filesystem::path catalogCacheFile(const std::string& source,const std::filesystem::path& cacheDir) {
    Sha256 hash;hash.update(source.data(),source.size());
    return (cacheDir.empty()?defaultCatalogCacheDir():cacheDir)/("metadata-"+to_hex(hash.finish()).substr(0,16)+".json");
}
namespace {
constexpr size_t maxBytes=512*1024*1024;
std::string decode(std::string body) {
    if(body.size()<2 || (unsigned char)body[0]!=0x1f || (unsigned char)body[1]!=0x8b)return body;
    z_stream z{};
    if(inflateInit2(&z,16+MAX_WBITS)!=Z_OK)throw std::runtime_error("cannot initialize catalog decompression");
    struct End { z_stream* z; ~End(){inflateEnd(z);} } end{&z};
    z.next_in=reinterpret_cast<Bytef*>(body.data());z.avail_in=body.size();
    std::string output;std::array<char,65536> block;
    int status;
    do {
        z.next_out=reinterpret_cast<Bytef*>(block.data());z.avail_out=block.size();
        status=inflate(&z,Z_NO_FLUSH);
        if(status!=Z_OK && status!=Z_STREAM_END)throw std::runtime_error("invalid gzip catalog");
        output.append(block.data(),block.size()-z.avail_out);
        if(output.size()>maxBytes)throw std::runtime_error("catalog exceeds size limit");
    }while(status!=Z_STREAM_END);
    return output;
}
std::pair<std::string,HttpResponse> request(const std::string& url,const std::string& etag,const CatalogLoadOptions& limits) {
    for(const double timeout:{limits.timeoutSeconds,limits.totalTimeoutSeconds})
        if(!std::isfinite(timeout)||timeout<=0||timeout>86400)throw std::invalid_argument("catalog timeouts must be in (0, 86400] seconds");
    const auto throwIfCancelled=[&]{if(limits.cancel&&limits.cancel->load(std::memory_order_acquire))throw Cancelled("catalog download cancelled");};
    throwIfCancelled();
    HttpOptions options;options.retries=0;
    options.connect_timeout_ms=std::max(1L,long(limits.timeoutSeconds*1000));
    options.stall_timeout_s=long(std::ceil(limits.timeoutSeconds));
    options.request_timeout_ms=std::max(1L,long(limits.totalTimeoutSeconds*1000));
    auto& client=*httpClient(options);std::string body;
    std::vector<std::pair<std::string,std::string>> headers;
    if(!etag.empty())headers.emplace_back("If-None-Match",etag);
    const auto response=client.get_stream(url,[&]{body.clear();},[&](const char* p,size_t n){
        throwIfCancelled();
        if(n>maxBytes-body.size())throw std::runtime_error("catalog exceeds size limit");body.append(p,n);
    },headers);
    if(response.status==404)throw std::runtime_error("catalog not found: "+url);
    return {decode(std::move(body)),response};
}
}
std::string readCatalogFile(const std::filesystem::path& path) {
    std::ifstream in(path,std::ios::binary);
    if(!in)throw std::runtime_error("cannot open catalog: "+utf8String(path));
    std::string body;std::array<char,65536> block;
    while(in){in.read(block.data(),block.size());body.append(block.data(),in.gcount());if(body.size()>maxBytes)throw std::runtime_error("catalog exceeds size limit");}
    if(!in.eof())throw std::runtime_error("cannot read catalog: "+utf8String(path));
    return decode(std::move(body));
}
CatalogLoadResult loadCatalog(const std::string& source,const CatalogLoadOptions& options) {
    if(!source.starts_with("https://")&&!source.starts_with("http://"))return {loadOpenDataManifestFile(utf8Path(source)),false,false,{}};
    static std::mutex cacheMutex;
    std::lock_guard lock(cacheMutex);
    std::optional<OpenDataManifest> cached;
    nlohmann::json info=nlohmann::json::object();
    const auto now=std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    const auto infoPath=utf8String(options.cacheFile)+".info.json";
    if(!options.cacheFile.empty())try {
        info=nlohmann::json::parse(readCatalogFile(utf8Path(infoPath)));
        if(info.value("source",std::string{})==source)cached=loadOpenDataManifestFile(options.cacheFile,source);
    }catch(const std::exception&){}
    if(cached&&!options.refresh&&now-info.value("checked_at",0.)<options.maxAgeSeconds)return {*cached,true,true,{}};
    try {
        auto [body,response]=request(source,cached?info.value("etag",std::string{}):std::string{},options);
        if(response.status==304&&!cached)throw std::runtime_error("catalog returned 304 without cached content");
        auto manifest=response.status==304?*cached:parseOpenDataManifest(body,source);
        std::string warning;
        // A 304 confirms the body already in the cache file.
        bool onDisk=response.status==304;
        // A cache folder that cannot be written does not make the downloaded catalog unusable,
        // but readers of the cache file do not see it: onDisk stays false.
        if(!options.cacheFile.empty())try {
            if(response.status!=304) {
                atomic_write(utf8String(options.cacheFile), reinterpret_cast<const std::uint8_t*>(body.data()), body.size());
                onDisk=true;
            }
            const auto infoText = nlohmann::json{{"source",source},{"checked_at",now},{"etag",response.etag.empty()?info.value("etag",std::string{}):response.etag}}.dump();
            atomic_write(infoPath, reinterpret_cast<const std::uint8_t*>(infoText.data()), infoText.size());
        }catch(const std::exception& e){if(cached&&!onDisk)throw;warning=std::string("catalog not cached: ")+e.what();}
        return {std::move(manifest),response.status==304,onDisk,std::move(warning)};
    }catch(const Cancelled&){throw;
    }catch(const std::exception& e){if(cached)return {*cached,true,true,e.what()};throw;}
}
std::pair<int,std::string> catalogVolumeWindingHandedness(const std::string& volume) {
    const auto loaded=loadCatalog();
    const OpenDataSample* sample=nullptr;
    const OpenDataVolume* found=nullptr;
    for(const auto& candidate:loaded.manifest.samples)
        if(const auto* entry=candidate.findVolume(volume)) {
            if(found) throw std::runtime_error("the catalog lists volume "+volume+" under several samples");
            sample=&candidate;
            found=entry;
        }
    if(!found) throw std::runtime_error("the open-data catalog lists no volume "+volume);
    const auto handedness=windingHandedness(found->orientation);
    if(!handedness) {
        std::string missing;
        if(!found->orientation.zTopToBottom) missing+=" z_direction_is_top_to_bottom";
        if(!found->orientation.leftHandedCoordinates) missing+=" left_handed_coordinates";
        throw std::runtime_error("the open-data catalog does not orient volume "+sample->id+"/"+volume+
                                 " (unset:"+missing+"); state the direction by hand with vc_winding_handedness --set +1 or --set -1");
    }
    return {*handedness,"catalog "+sample->id+"/"+volume};
}
}

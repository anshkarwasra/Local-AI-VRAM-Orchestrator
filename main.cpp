#include "../cpp-httplib/httplib.h"
#include <nlohmann/json.hpp>
#include <nvml.h>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>

#ifdef _WIN32
#include <windows.h>
uint64_t freeRam() {
  MEMORYSTATUSEX m{};
  m.dwLength = sizeof(m);
  if (!GlobalMemoryStatusEx(&m)) return 0;
  return m.ullAvailPhys;
}
#else
#include <fstream>
uint64_t freeRam() {
  std::ifstream f("/proc/meminfo");
  std::string key, unit;
  uint64_t kb;
  while (f >> key >> kb >> unit) {
    if (key == "MemAvailable:") return kb * 1024;
  }
  return 0;
}
#endif

using json = nlohmann::json;

uint64_t freeVram() {
  nvmlDevice_t dev;
  nvmlMemory_t mem;
  if (nvmlDeviceGetHandleByIndex(0, &dev) != NVML_SUCCESS ||
      nvmlDeviceGetMemoryInfo(dev, &mem) != NVML_SUCCESS) return 0;
  return mem.free;
}

double toGB(uint64_t bytes) {
  return bytes / (1024.0 * 1024.0 * 1024.0);
}

enum class Route { CPU, GPU, QUEUE };

const std::map<std::string, double> modelMemoryGB = {
  {"qwen2.5:7b", 5.5},
};

json loadedModels() {
  httplib::Client ollama("localhost", 11434);
  auto r = ollama.Get("/api/ps");
  if (!r || r->status != 200) return json::array();
  json j = json::parse(r->body, nullptr, false);
  if (!j.is_object() || !j.contains("models") || !j["models"].is_array()) return json::array();
  return j["models"];
}

Route decide(const std::string& modelName, double need) {
  uint64_t vram = freeVram();
  uint64_t ram = freeRam();
  for (const auto& m : loadedModels()) {
    uint64_t size = m.value("size", uint64_t{0});
    uint64_t sizeVram = m.value("size_vram", uint64_t{0});
    if (m.value("name", "") == modelName && sizeVram > 0) return Route::GPU;
    vram += sizeVram;
    if (size > sizeVram) ram += size - sizeVram; // offloading remaining weights to ram
  }
  if (toGB(vram) > need + 0.5) return Route::GPU;
  if (toGB(ram) > need + 2.0) return Route::CPU;
  return Route::QUEUE;
}

std::mutex queueMutex;
std::condition_variable queueCv;
bool busy = false;

struct Slot {
  bool held = false;
  Route route = Route::QUEUE;

  Slot(const std::string& modelName, double need, std::chrono::seconds timeout) {
    auto deadline = std::chrono::steady_clock::now() + timeout;
    std::unique_lock<std::mutex> lock(queueMutex);
    while (std::chrono::steady_clock::now() < deadline) {
      if (!busy) {
        route = decide(modelName, need);
        if (route != Route::QUEUE) {
          busy = true;
          held = true;
          return;
        }
      }
      queueCv.wait_for(lock, std::chrono::seconds(2));
    }
  }

  ~Slot() {
    if (!held) return;
    {
      std::lock_guard<std::mutex> lock(queueMutex);
      busy = false;
    }
    queueCv.notify_all();
  }

  Slot(const Slot&) = delete;
  Slot& operator=(const Slot&) = delete;
};

void fail(httplib::Response& res, int status, const std::string& message) {
  res.status = status;
  res.set_content(json{{"error", message}}.dump(), "application/json");
}

int main() {
  if (nvmlInit() != NVML_SUCCESS) {
    std::fprintf(stderr, "nvmlInit failed\n");
    return 1;
  }

  httplib::Server svr;
  auto handle = [](const httplib::Request& req, httplib::Response& res) {
    json body = json::parse(req.body, nullptr, false);
    if (!body.is_object() || !body.contains("model") || !body["model"].is_string())
      return fail(res, 400, "invalid request");

    std::string modelName = body["model"];
    auto entry = modelMemoryGB.find(modelName);
    if (entry == modelMemoryGB.end())
      return fail(res, 400, "unknown model");

    Slot slot(modelName, entry->second, std::chrono::seconds(120));
    if (!slot.held)
      return fail(res, 503, "timed out waiting for resources");

    body["stream"] = false;
    body["options"]["num_ctx"] = 8192;
    if (slot.route == Route::CPU)
      body["options"]["num_gpu"] = 0;

    httplib::Client ollama("localhost", 11434);
    ollama.set_read_timeout(600);

    auto r = ollama.Post(req.path, body.dump(), "application/json");
    if (!r) return fail(res, 502, "ollama unreachable");
    res.status = r->status;
    res.set_content(r->body, "application/json");
  };
  svr.Post("/api/generate",handle);
  svr.Post("/api/chat",handle);

  bool ok = svr.listen("127.0.0.1", 8080);
  nvmlShutdown();
  return ok ? 0 : 1;
}
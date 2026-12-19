// Host-only extension. Keep Python, descriptor construction and control
// collectives out of the CUDA submission loop.
#include <cuda_runtime_api.h>
#include <nvtx3/nvToolsExt.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
#define CUDA(expr) check((expr), #expr)

struct Buffer {
    void* ptr = nullptr;
    size_t bytes = 0;

    void* address(size_t offset, size_t length) const {
        if (!length || offset > bytes || length > bytes - offset)
            throw std::out_of_range("copy outside buffer");
        return static_cast<char*>(ptr) + offset;
    }
};
using Buffers = std::vector<Buffer>;
using Handles = std::map<int, std::vector<std::pair<size_t, py::bytes>>>;
using Segment = std::array<size_t, 5>;  // same order as nvlink.Segment
using Batch = std::vector<std::pair<int, std::vector<Segment>>>;

void allocate_buffers(Buffers& buffers, const std::vector<size_t>& sizes) {
    // Distinct cudaMalloc calls can still yield adjacent addresses. Reserve
    // an unused tail on every split allocation, including exported buffers.
    const size_t guard = sizes.size() > 1 ? 256 : 0;
    for (auto bytes : sizes) {
        if (!bytes || bytes > SIZE_MAX - guard) throw std::invalid_argument("invalid buffer size");
        buffers.push_back({nullptr, bytes});
        CUDA(cudaMalloc(&buffers.back().ptr, bytes + guard));
    }
}

struct PeerCopy {
    std::vector<void*> dst, src;
    std::vector<size_t> sizes;
    cudaMemcpyAttributes attributes{};
    size_t first = 0;

    PeerCopy() { attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream; }

    void submit(cudaStream_t stream) {
#if CUDART_VERSION >= 13000
        CUDA(cudaMemcpyBatchAsync(dst.data(), src.data(), sizes.data(), sizes.size(),
                                  &attributes, &first, 1, stream));
#else
        size_t failed = 0;
        CUDA(cudaMemcpyBatchAsync(dst.data(), src.data(), sizes.data(), sizes.size(),
                                  &attributes, &first, 1, &failed, stream));
#endif
    }
};

// One writer per cache line in the shared mapping. A fast peer may already
// have published a later round when a slow peer reads its arrival.
constexpr size_t slot_bytes = 64;
constexpr size_t stride = slot_bytes / sizeof(uint64_t);
static_assert(__atomic_always_lock_free(sizeof(uint64_t), nullptr));

struct Proxy {
    int rank, world;
    cudaStream_t stream{};
    Buffers inputs;
    std::map<int, Buffers> receives, imports;
    std::vector<std::vector<PeerCopy>> batches;
    uint64_t round = 0;

    Proxy(int rank, int world) : rank(rank), world(world) {
        int count = 0;
        CUDA(cudaGetDeviceCount(&count));
        if (count < world) throw std::runtime_error("too few visible CUDA devices");
        CUDA(cudaSetDevice(rank));
        CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }

    void allocate(const std::vector<size_t>& sizes,
                  const std::map<int, std::vector<size_t>>& incoming) {
        allocate_buffers(inputs, sizes);
        for (const auto& [peer, capacities] : incoming) {
            allocate_buffers(receives[peer], capacities);
            for (auto buf : receives[peer]) CUDA(cudaMemset(buf.ptr, 0, buf.bytes));
        }
    }

    void write(size_t index, const std::string& data) {
        auto buf = inputs.at(index);
        if (buf.bytes != data.size()) throw std::invalid_argument("input size mismatch");
        CUDA(cudaMemcpy(buf.ptr, data.data(), buf.bytes, cudaMemcpyHostToDevice));
    }

    py::bytes read(int peer, size_t index) const {
        auto buf = receives.at(peer).at(index);
        std::string data(buf.bytes, '\0');
        CUDA(cudaMemcpy(data.data(), buf.ptr, buf.bytes, cudaMemcpyDeviceToHost));
        return py::bytes(data);
    }

    Handles export_handles() const {
        CUDA(cudaDeviceSynchronize());  // finish initialization before exposing buffers
        Handles result;
        for (const auto& [peer, buffers] : receives) {
            for (auto buf : buffers) {
                cudaIpcMemHandle_t handle{};
                CUDA(cudaIpcGetMemHandle(&handle, buf.ptr));
                result[peer].emplace_back(buf.bytes,
                    py::bytes(reinterpret_cast<const char*>(&handle), sizeof(handle)));
            }
        }
        return result;
    }

    void prepare(const Handles& handles, const std::vector<Batch>& plan) {
        for (const auto& [peer, descriptors] : handles) {
            int access = 0;
            CUDA(cudaDeviceCanAccessPeer(&access, rank, peer));
            if (!access) throw std::runtime_error("P2P unavailable to GPU " + std::to_string(peer));
            for (const auto& [size, raw] : descriptors) {
                cudaIpcMemHandle_t handle{};
                const std::string data = raw;
                if (data.size() != sizeof(handle)) throw std::invalid_argument("invalid IPC handle");
                std::memcpy(&handle, data.data(), sizeof(handle));
                auto& buffer = imports[peer].emplace_back();
                buffer.bytes = size;
                CUDA(cudaIpcOpenMemHandle(&buffer.ptr, handle, cudaIpcMemLazyEnablePeerAccess));
            }
        }
        for (const auto& batch : plan) {
            auto& calls = batches.emplace_back();
            for (const auto& [peer, segments] : batch) {
                if (segments.empty()) continue;
                auto& call = calls.emplace_back();
                for (auto [src, a, dst, b, bytes] : segments) {
                    call.src.push_back(inputs.at(src).address(a, bytes));
                    call.dst.push_back(imports.at(peer).at(dst).address(b, bytes));
                    call.sizes.push_back(bytes);
                }
            }
        }
    }

    void arrive(uint64_t* slots) {
        __atomic_store_n(slots + rank * stride, ++round, __ATOMIC_RELEASE);
        const auto start = std::chrono::steady_clock::now();
        for (int peer = 0; peer < world; ++peer) {
            unsigned polls = 0;
            while (__atomic_load_n(slots + peer * stride, __ATOMIC_ACQUIRE) < round) {
                if (++polls % 4096 == 0 &&
                    std::chrono::steady_clock::now() - start > std::chrono::seconds(60))
                    throw std::runtime_error("batch barrier timed out waiting for GPU " + std::to_string(peer));
            }
        }
    }

    void replay(const std::string& label, size_t iterations, py::object shared) {
        if (batches.empty()) return;  // passive receiver in A/B
        py::buffer_info mapping;
        if (!shared.is_none()) {
            mapping = py::cast<py::buffer>(shared).request(true);
            if (mapping.size != static_cast<py::ssize_t>(world * slot_bytes))
                throw std::invalid_argument("invalid barrier size");
        }
        py::gil_scoped_release release;
        nvtxRangePushA(label.c_str());
        try {
            for (size_t i = 0; i < iterations; ++i) {
                for (auto& batch : batches) {
                    if (mapping.ptr) arrive(static_cast<uint64_t*>(mapping.ptr));
                    for (auto& copy : batch) copy.submit(stream);
                    CUDA(cudaStreamSynchronize(stream));
                }
            }
        } catch (...) {
            nvtxRangePop();
            cudaStreamSynchronize(stream);  // drain any earlier successful submissions
            throw;
        }
        nvtxRangePop();
    }

    void close_imports() {
        for (auto& [peer, buffers] : imports) {
            for (auto& buf : buffers) {
                if (buf.ptr) CUDA(cudaIpcCloseMemHandle(buf.ptr));
                buf.ptr = nullptr;
            }
        }
        imports.clear();
    }

    ~Proxy() {
        for (auto& [peer, buffers] : imports)
            for (auto buf : buffers) if (buf.ptr) cudaIpcCloseMemHandle(buf.ptr);
        for (auto& [peer, buffers] : receives)
            for (auto buf : buffers) if (buf.ptr) cudaFree(buf.ptr);
        for (auto buf : inputs) if (buf.ptr) cudaFree(buf.ptr);
        cudaStreamDestroy(stream);
    }
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("slot_bytes") = slot_bytes;
    py::class_<Proxy>(m, "Proxy")
        .def(py::init<int, int>())
        .def("allocate", &Proxy::allocate)
        .def("write", &Proxy::write)
        .def("read", &Proxy::read)
        .def("export_handles", &Proxy::export_handles)
        .def("prepare", &Proxy::prepare)
        .def("replay", &Proxy::replay)
        .def("close_imports", &Proxy::close_imports);
}

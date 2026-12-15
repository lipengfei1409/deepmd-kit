// SPDX-License-Identifier: LGPL-3.0-or-later
#include "dushmem_border.h"

// The SDK needs MPI_Comm to be declared before dushmemx_init_attr_t.
#include <dushmem.h>
#include <dushmemx.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace deepmd {
namespace dcu {
namespace {

// All threads of a block must pass identical addresses and sizes to DUSHMEM.
constexpr std::size_t kChunk = 256 * 1024;
constexpr int kThreads = 256;

__global__ void dushmem_send(char* inbox,
                             const char* outbox,
                             std::size_t bytes,
                             int destination) {
  const std::size_t offset = blockIdx.x * kChunk;
  const std::size_t count = bytes - offset < kChunk ? bytes - offset : kChunk;
  dushmemx_putmem_block(inbox + offset, outbox + offset, count, destination);
}

__global__ void dushmem_recv(char* inbox,
                             const char* outbox,
                             std::size_t bytes,
                             int source) {
  const std::size_t offset = blockIdx.x * kChunk;
  const std::size_t count = bytes - offset < kChunk ? bytes - offset : kChunk;
  dushmemx_getmem_block(inbox + offset, outbox + offset, count, source);
}

void check_mpi(int rc) {
  if (rc != MPI_SUCCESS) {
    throw std::runtime_error("DUSHMEM border: MPI control operation failed");
  }
}

void check_hip(hipError_t rc) {
  if (rc != hipSuccess) {
    throw std::runtime_error(std::string("DUSHMEM border: ") +
                             hipGetErrorString(rc));
  }
}

// DUSHMEM binds one device and one ordered set of PEs at initialization.
// The MPI_COMM_SELF delete callback runs while MPI is still usable, unlike
// a static destructor in an operator library loaded by LAMMPS.
struct Runtime {
  std::mutex mutex;
  MPI_Comm comm = MPI_COMM_NULL;
  int device = -1;
  char* buffer = nullptr;
  std::size_t capacity = 0;
};

Runtime runtime;

int finalize_border(MPI_Comm, int, void*, void*) {
  int previous = -1;
  if (hipGetDevice(&previous) != hipSuccess ||
      hipSetDevice(runtime.device) != hipSuccess) {
    return MPI_ERR_OTHER;
  }
  if (runtime.buffer) {
    dushmem_free(runtime.buffer);
  }
  dushmem_finalize();
  const int rc = MPI_Comm_free(&runtime.comm);
  return hipSetDevice(previous) == hipSuccess ? rc : MPI_ERR_OTHER;
}

void check_devices(MPI_Comm comm, int rank, int device) {
  MPI_Comm local;
  check_mpi(MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL,
                                &local));
  int local_size;
  check_mpi(MPI_Comm_size(local, &local_size));
  constexpr int width = 64;
  char bus[width] = {};
  const bool valid = hipDeviceGetPCIBusId(bus, width, device) == hipSuccess;
  std::vector<char> buses(local_size * width);
  check_mpi(MPI_Allgather(bus, width, MPI_CHAR, buses.data(), width, MPI_CHAR,
                          local));
  check_mpi(MPI_Comm_free(&local));
  int matches = 0;
  for (int i = 0; i < local_size; ++i) {
    matches += std::strcmp(bus, buses.data() + i * width) == 0;
  }
  int ok = valid && matches == 1;
  check_mpi(MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm));
  if (!ok) {
    throw std::runtime_error("DUSHMEM border requires one rank per DCU");
  }
}

void initialize(MPI_Comm comm, int size, int rank, int device) {
  check_devices(comm, rank, device);
  check_mpi(MPI_Comm_dup(comm, &runtime.comm));
#ifdef DUSHMEMX_INIT_ATTR_INITIALIZER
  dushmemx_init_attr_t attr = DUSHMEMX_INIT_ATTR_INITIALIZER;
#else
  dushmemx_init_attr_t attr = {};
#endif
  attr.mpi_comm = &runtime.comm;
  const int rc = dushmemx_init_attr(DUSHMEMX_INIT_WITH_MPI_COMM, &attr);
  int ok = rc == 0;
  check_mpi(MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm));
  if (!ok) {
    check_mpi(MPI_Comm_free(&runtime.comm));
    throw std::runtime_error(
        "DUSHMEM initialization failed on at least one PE, "
        "local status " +
        std::to_string(rc));
  }
  ok = dushmem_my_pe() == rank && dushmem_n_pes() == size;
  check_mpi(MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm));
  if (!ok) {
    dushmem_finalize();
    check_mpi(MPI_Comm_free(&runtime.comm));
    throw std::runtime_error("DUSHMEM PE order differs from MPI ranks");
  }
  runtime.device = device;
  int key;
  check_mpi(MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, finalize_border, &key,
                                   nullptr));
  check_mpi(MPI_Comm_set_attr(MPI_COMM_SELF, key, &runtime));
  check_mpi(MPI_Comm_free_keyval(&key));
  const char* debug = std::getenv("DP_COMM_DEBUG");
  if (debug && std::strcmp(debug, "1") == 0) {
    std::fprintf(stderr, "[DP_COMM] backend=dushmem rank=%d pe=%d device=%d\n",
                 rank, dushmem_my_pe(), device);
  }
}

// Every PE must execute the same sequence of stream barriers. Validate both
// endpoints of nonempty messages before any RMA can touch a peer's buffer.
std::size_t required_capacity(MPI_Comm comm, int size, const BorderPlan& p) {
  struct Route {
    int to, from, sent, received;
  };
  if (p.nswap < 0 || static_cast<std::size_t>(p.nswap) >
                         std::numeric_limits<int>::max() / sizeof(Route)) {
    throw std::overflow_error("DUSHMEM border: invalid swap count");
  }
  if (!p.nswap) {
    return 0;
  }
  std::vector<Route> local(p.nswap);
  for (int i = 0; i < p.nswap; ++i) {
    local[i] = {p.sendproc[i], p.recvproc[i], p.sendnum[i], p.recvnum[i]};
  }
  std::vector<Route> routes(local.size() * size);
  const int bytes = p.nswap * sizeof(Route);
  check_mpi(MPI_Allgather(local.data(), bytes, MPI_BYTE, routes.data(), bytes,
                          MPI_BYTE, comm));
  int rows = 0;
  for (int r = 0; r < size; ++r) {
    for (int i = 0; i < p.nswap; ++i) {
      const auto& m = routes[r * p.nswap + i];
      if (m.sent < 0 || m.received < 0 ||
          (m.sent &&
           (m.to < 0 || m.to >= size || routes[m.to * p.nswap + i].from != r ||
            routes[m.to * p.nswap + i].received != m.sent)) ||
          (m.received && (m.from < 0 || m.from >= size ||
                          routes[m.from * p.nswap + i].to != r ||
                          routes[m.from * p.nswap + i].sent != m.received))) {
        throw std::runtime_error("DUSHMEM border: inconsistent route at rank " +
                                 std::to_string(r) + " swap " +
                                 std::to_string(i));
      }
      rows = std::max(rows, m.sent);
    }
  }
  if (rows &&
      p.row_bytes > std::numeric_limits<std::size_t>::max() / 2 / rows) {
    throw std::overflow_error("DUSHMEM border buffer size overflow");
  }
  return rows * p.row_bytes;
}

}  // namespace

BorderExchange::BorderExchange(MPI_Comm comm,
                               int size,
                               int rank,
                               int device,
                               hipStream_t stream,
                               BorderPlan plan)
    : rank_(rank), stream_(stream), plan_(plan) {
  if (size <= 1) {
    return;
  }
  std::unique_lock<std::mutex> guard(runtime.mutex);
  // Check mode and layout together, including ranks with no payload.
  enum Mode : std::uint64_t { cpu, first_use, reuse, incompatible };
  Mode mode = cpu;
  if (device >= 0) {
    mode = first_use;
    if (runtime.comm != MPI_COMM_NULL) {
      int relation;
      check_mpi(MPI_Comm_compare(runtime.comm, comm, &relation));
      mode = runtime.device == device &&
                     (relation == MPI_IDENT || relation == MPI_CONGRUENT)
                 ? reuse
                 : incompatible;
    }
  }
  using Header = std::array<std::uint64_t, 4>;
  const Header header =
      mode == cpu
          ? Header{}
          : Header{mode, static_cast<std::uint64_t>(plan.nswap), plan.row_bytes,
                   static_cast<std::uint64_t>(plan.backward)};
  std::vector<Header> headers(size);
  check_mpi(MPI_Allgather(header.data(), 4, MPI_UINT64_T, headers.data(), 4,
                          MPI_UINT64_T, comm));
  if (!std::all_of(headers.begin(), headers.end(),
                   [&](const Header& h) { return h == header; }) ||
      mode == incompatible) {
    throw std::runtime_error(
        "DUSHMEM border: incompatible communicator, device, direction or "
        "layout");
  }
  if (mode == cpu) {
    return;
  }
  const auto capacity = required_capacity(comm, size, plan);
  if (mode == first_use) {
    initialize(comm, size, rank, device);
  }
  if (capacity > runtime.capacity) {
    if (runtime.buffer) {
      dushmem_free(runtime.buffer);
    }
    runtime.capacity = 0;
    runtime.buffer = static_cast<char*>(dushmem_malloc(2 * capacity));
    int ok = runtime.buffer != nullptr;
    check_mpi(MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm));
    if (!ok) {
      // A partial allocation cannot be freed collectively. Let finalize
      // reclaim the symmetric heap on all PEs.
      runtime.buffer = nullptr;
      throw std::runtime_error(
          "DUSHMEM border allocation failed; check DUSHMEM_SYMMETRIC_SIZE");
    }
    runtime.capacity = capacity;
  }
  lock_ = std::move(guard);
}

void BorderExchange::exchange(int swap, const void* send, void* recv) const {
  const auto sent = plan_.sendnum[swap] * plan_.row_bytes;
  const auto received = plan_.recvnum[swap] * plan_.row_bytes;
  const int to = plan_.sendproc[swap];
  const int from = plan_.recvproc[swap];
  char* outbox = runtime.buffer;
  char* inbox = outbox ? outbox + runtime.capacity : nullptr;
  if (sent && to == rank_) {
    check_hip(
        hipMemcpyAsync(recv, send, sent, hipMemcpyDeviceToDevice, stream_));
  } else if (sent) {
    check_hip(
        hipMemcpyAsync(outbox, send, sent, hipMemcpyDeviceToDevice, stream_));
    if (!plan_.backward) {
      hipLaunchKernelGGL(dushmem_send, dim3((sent + kChunk - 1) / kChunk),
                         dim3(kThreads), 0, stream_, inbox, outbox, sent, to);
      check_hip(hipGetLastError());
    }
  }
  // Forward: complete the remote puts. Backward: publish the gradient rows
  // before the receivers pull them. Self and empty swaps participate too.
  dushmemx_barrier_all_on_stream(stream_);
  check_hip(hipGetLastError());
  if (received && from != rank_) {
    if (plan_.backward) {
      hipLaunchKernelGGL(dushmem_recv, dim3((received + kChunk - 1) / kChunk),
                         dim3(kThreads), 0, stream_, inbox, outbox, received,
                         from);
      check_hip(hipGetLastError());
    }
    check_hip(hipMemcpyAsync(recv, inbox, received, hipMemcpyDeviceToDevice,
                             stream_));
  }
  // No PE may reuse either slot until its peer has consumed this round.
  dushmemx_barrier_all_on_stream(stream_);
  check_hip(hipGetLastError());
}

void BorderExchange::finish() const {
  check_hip(hipStreamSynchronize(stream_));
}

}  // namespace dcu
}  // namespace deepmd

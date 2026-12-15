// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <hip/hip_runtime.h>
#include <mpi.h>

#include <cstddef>
#include <mutex>

namespace deepmd {
namespace dcu {

// Borrowed host arrays, already reversed by Border::backward_t for gradients.
struct BorderPlan {
  int nswap;
  const int* sendproc;
  const int* recvproc;
  const int* sendnum;
  const int* recvnum;
  std::size_t row_bytes;
  bool backward;
};

// One border_op call holds the process-wide symmetric buffers until finish().
class BorderExchange {
 public:
  BorderExchange(MPI_Comm comm,
                 int size,
                 int rank,
                 int device,
                 hipStream_t stream,
                 BorderPlan plan);
  bool active() const { return lock_.owns_lock(); }
  void exchange(int swap, const void* send, void* recv) const;
  void finish() const;

 private:
  std::unique_lock<std::mutex> lock_;
  const int rank_;
  const hipStream_t stream_;
  const BorderPlan plan_;
};

}  // namespace dcu
}  // namespace deepmd

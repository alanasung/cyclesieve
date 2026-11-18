#include "binary_io.hpp"

#include <cstdio>
#include <memory>
#include <stdexcept>

namespace cyclesieve {
namespace {

constexpr uint32_t kGraphMagic = 0x31475343;   // "CSG1"
constexpr uint32_t kCountsMagic = 0x314D5343;  // "CSM1"

struct FileCloser {
  void operator()(std::FILE* file) const { std::fclose(file); }
};
using File = std::unique_ptr<std::FILE, FileCloser>;

File open_file(const std::string& path, const char* mode) {
  File file(std::fopen(path.c_str(), mode));
  if (!file) throw std::runtime_error("cannot open " + path);
  return file;
}

template <class T>
void read_exact(std::FILE* file, T* data, uint64_t count, const std::string& path) {
  if (std::fread(data, sizeof(T), count, file) != count) {
    throw std::runtime_error("truncated file: " + path);
  }
}

template <class T>
void write_exact(std::FILE* file, const T* data, uint64_t count, const std::string& path) {
  if (std::fwrite(data, sizeof(T), count, file) != count) {
    throw std::runtime_error("short write: " + path);
  }
}

}  // namespace

EdgeList read_graph(const std::string& path) {
  File file = open_file(path, "rb");
  uint32_t magic = 0;
  uint32_t num_nodes = 0;
  uint64_t num_edges = 0;
  read_exact(file.get(), &magic, 1, path);
  if (magic != kGraphMagic) throw std::runtime_error("not a CSG1 graph file: " + path);
  read_exact(file.get(), &num_nodes, 1, path);
  read_exact(file.get(), &num_edges, 1, path);

  EdgeList edges;
  edges.num_nodes = num_nodes;
  edges.src.resize(num_edges);
  edges.dst.resize(num_edges);
  edges.time.resize(num_edges);
  read_exact(file.get(), edges.src.data(), num_edges, path);
  read_exact(file.get(), edges.dst.data(), num_edges, path);
  read_exact(file.get(), edges.time.data(), num_edges, path);

  for (uint64_t e = 0; e < num_edges; ++e) {
    if (edges.src[e] >= num_nodes || edges.dst[e] >= num_nodes) {
      throw std::runtime_error("edge endpoint out of range in " + path);
    }
  }
  return edges;
}

void write_counts(const std::string& path, const MotifCounts& counts) {
  File file = open_file(path, "wb");
  const uint32_t header[4] = {kCountsMagic, counts.max_cycle_length, counts.edge_columns,
                              counts.node_columns};
  const uint64_t sizes[2] = {counts.num_edges, counts.num_nodes};
  write_exact(file.get(), header, 4, path);
  write_exact(file.get(), sizes, 2, path);
  write_exact(file.get(), counts.edge.data(), counts.edge.size(), path);
  write_exact(file.get(), counts.node.data(), counts.node.size(), path);
}

}  // namespace cyclesieve

// Little-endian binary files shared with the Python side (see cyclesieve/graph_io.py).
//
// Graph:  u32 magic "CSG1", u32 num_nodes, u64 num_edges, u32 src[m], u32 dst[m], u32 time[m]
// Counts: u32 magic "CSM1", u32 max_cycle_length, u32 edge_columns, u32 node_columns,
//         u64 num_edges, u64 num_nodes, u64 edge[m * edge_columns], u64 node[n * node_columns]
#pragma once

#include <string>

#include "graph.hpp"
#include "motifs.hpp"

namespace cyclesieve {

EdgeList read_graph(const std::string& path);
void write_counts(const std::string& path, const MotifCounts& counts);

}  // namespace cyclesieve

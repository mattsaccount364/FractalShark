#ifndef LLIST_H
#define LLIST_H

#include "heap.h"
#include <stdint.h>

namespace FractalShark {

void add_node(bin_t *bin, node_t *node, uint64_t in_bin);
void remove_node(bin_t *bin, node_t *node, uint64_t in_bin);

node_t *get_best_fit(bin_t *list, size_t size);
node_t *get_last_node(bin_t *list);

node_t *next(node_t *current);
node_t *prev(node_t *current);

} // namespace FractalShark

#endif

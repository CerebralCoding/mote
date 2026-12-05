// What the vision tower's own kernels share. Its rows are an image's patches in merge order: 2 x 2 blocks of
// patches, the blocks row by row of the image, so that four rows in a line are one of the trunk's tokens.
#include "model.h"

// `rows` patches, `gw` of them across the image.
struct Grid {
    uint rows;
    uint gw;
};

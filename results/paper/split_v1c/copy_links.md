# Copy links behind split v1c

63 links: 13 from the eye check of the 24 closest pairs, covering 12 distinct pairs (the closest pairs were ranked by hash and by embedding, so a pair can be listed twice), and 50 keypoint-verified pairs (50 distinct). 10 pairs were found by both routes, so 12 + 50 - 10 = 52 distinct photo pairs. 0 links joined photos already in one v1 group; the others joined 66 v1 groups into 30 merged groups (24 groups of 2, 6 groups of 3 v1 groups).

Grouping: union-find over the v1 groups (MD5 + dHash) and every link, so each v1c group is a connected component: if A is linked to B and B to C, all three share a group even when A and C were never linked. 1 pairs of v1 groups were joined only through such a chain. Groups: 469 in v1, 433 in v1c (checked against data/mouth/mod/split_v1c/split.csv). Every link's two photographs share a v1c group and partition (checked).

Links that crossed split v1's partitions: 34. Linked pairs of different classes: 0.

One row per link in copy_links.csv: both file names, how the link was found, its score, the eye verdict, both photos' class, v1 partition and v1 group, and the shared v1c group and partition.

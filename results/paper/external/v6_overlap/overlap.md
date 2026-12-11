# v6 external training photos against the Sri Lankan test photos

2763 v6 source images (all images in the source folders, a superset of the 628 used; full images, not crops) against 3000 Sri Lankan photos. No images are stored here.

| Check | Result |
|---|---|
| Identical files (MD5) | 0 |
| Flip/rotation-invariant dHash <= 6 (the MOD copy threshold) | 219 pairs |
| v6 images with any Sri Lankan photo at dHash <= 10 | 676 |
| Smallest dHash distance | 0 |
| Highest DINOv2-small cosine (best of 8 orientations) | 0.999 |
| Candidate pairs (cosine >= 0.85 or dHash <= 10) | 58455 (keypoint-checked: the 5000 closest, plus every pair at dHash <= 6: 5151) |
| Keypoint cut-off (max of 500 random pairs + 1, at least 15) | 15 inliers |
| Verified copies (SIFT + RANSAC) | **139** |
| v6 source files carrying a Sri Lankan file name | 156 (roboflow_pangil: 156 of 2605, mendeley_oral_images/Oral Images Dataset/original_data/malignant_lesions: 0 of 158) |
| Sri Lankan photos found in the v6 sources (copies or names) | 71 photos, 53 patients |
| v6 training photos (split_v2 'extra') from a Sri Lankan photo | 15 of 628 (7 photos, 4 patients) |

## Candidate pairs

| v6 image | Sri Lankan photo | Cosine | dHash | Inliers | Copy |
|---|---|---|---|---|---|
| roboflow_pangil\valid\images\R-79-04_jpg.rf.59645364067a66f172da98dbd961c8b0.jpg | R-79-04.jpg | 0.998 | 0 | 633 | yes |
| roboflow_pangil\train\images\R-163-03_jpg.rf.80ab1c5e698c4d77c220963d9a53a97e.jpg | R-163-03.jpg | 0.996 | 0 | 536 | yes |
| roboflow_pangil\train\images\R-163-01_jpg.rf.7790d3c9058d9fca0082d76268efd948.jpg | R-163-01.jpg | 0.999 | 0 | 483 | yes |
| roboflow_pangil\train\images\K-026-04_jpg.rf.25f9abd1670f25b8c626650b183446f9.jpg | K-026-04.jpg | 0.998 | 0 | 475 | yes |
| roboflow_pangil\train\images\R-163-03_jpg.rf.f2035c896c2ef69f1c4ee0d7c9f338f2.jpg | R-163-03.jpg | 0.931 | 14 | 408 | yes |
| roboflow_pangil\train\images\S-51-01_jpg.rf.3830da98e93e56d1601836fa6f08047a.jpg | S-51-01.jpg | 0.997 | 1 | 363 | yes |
| roboflow_pangil\train\images\N-076-01_jpg.rf.d4addc38fb7cdf44b698af11152ac970.jpg | N-076-01.jpg | 0.998 | 0 | 331 | yes |
| roboflow_pangil\train\images\R-163-01_jpg.rf.22b94332756aea4a7c64fcd1af409160.jpg | R-163-01.jpg | 0.916 | 19 | 300 | yes |
| roboflow_pangil\train\images\R-172-01_jpg.rf.466fea693f1bce28d162996c5ac772a4.jpg | R-172-01.jpg | 0.998 | 0 | 270 | yes |
| roboflow_pangil\train\images\R-200-02_jpg.rf.3c104a94a3642103b40147a01cbe92d2.jpg | R-200-02.jpg | 0.994 | 0 | 265 | yes |
| roboflow_pangil\train\images\R-163-01_jpg.rf.b314597b54343bd7e80bb1dfb9c4339b.jpg | R-163-01.jpg | 0.923 | 14 | 264 | yes |
| roboflow_pangil\train\images\R-252-03_jpg.rf.ad7f5ca2f1293b22f47be31585a85cdd.jpg | R-252-03.jpg | 0.998 | 0 | 252 | yes |
| roboflow_pangil\train\images\N-277-13_jpg.rf.10bc795efeba320912894dad31c4b8d1.jpg | N-277-13.jpg | 0.996 | 1 | 252 | yes |
| roboflow_pangil\train\images\K-026-04_jpg.rf.8eb35813f4ef54ea435975b03a37432e.jpg | K-026-04.jpg | 0.894 | 9 | 239 | yes |
| roboflow_pangil\train\images\R-200-02_jpg.rf.a9d30ec921e968199227a754cb265114.jpg | R-200-02.jpg | 0.915 | 16 | 233 | yes |
| roboflow_pangil\train\images\K-026-03_jpg.rf.097f955e05df5697f7c21d860c5c684f.jpg | K-026-03.jpg | 0.997 | 0 | 225 | yes |
| roboflow_pangil\train\images\R-65-07_jpg.rf.0315e865cd1a426203d6871af1f8ad88.jpg | R-65-07.jpg | 0.997 | 1 | 217 | yes |
| roboflow_pangil\train\images\N-107-01_jpg.rf.c9a1c39c36457afcb6882df7ffeb8c11.jpg | N-107-01.jpg | 0.998 | 0 | 216 | yes |
| roboflow_pangil\test\images\R-245-01_jpg.rf.04d4badfbbc4652ab205a02924fe739a.jpg | R-245-01.jpg | 0.999 | 0 | 205 | yes |
| roboflow_pangil\train\images\N-076-01_jpg.rf.783ee8fd282342efe430caa217327a2e.jpg | N-076-01.jpg | 0.886 | 10 | 205 | yes |
| roboflow_pangil\train\images\R-47-02_jpg.rf.278a9386216e98ffe58c88dee9f16278.jpg | R-47-02.jpg | 0.997 | 0 | 203 | yes |
| roboflow_pangil\train\images\R-257-02_jpg.rf.3bf635c13dd2d6b23e7bd7fc9d43f887.jpg | R-257-02.jpg | 0.999 | 0 | 201 | yes |
| roboflow_pangil\train\images\R-252-03_jpg.rf.019cf57ff100bbb6b0d7c11a724a0a8b.jpg | R-252-03.jpg | 0.947 | 18 | 197 | yes |
| roboflow_pangil\train\images\K-026-03_jpg.rf.cc1bd04eb11c9840ad1dc46272e75de0.jpg | K-026-03.jpg | 0.951 | 8 | 188 | yes |
| roboflow_pangil\train\images\N-185-05_jpg.rf.d3f98af1ed7924dc97e675a655aaf459.jpg | N-185-05.jpg | 0.996 | 0 | 185 | yes |
| roboflow_pangil\train\images\R-247-01_jpg.rf.73f686f59fd1e2c6b0018a2297c0c55c.jpg | R-247-01.jpg | 0.998 | 0 | 183 | yes |
| roboflow_pangil\train\images\K-026-04_jpg.rf.c399c8b1639fbec420c97e9056fedbf0.jpg | K-026-04.jpg | 0.891 | 16 | 179 | yes |
| roboflow_pangil\train\images\R-188-01_jpg.rf.14ce998b645e2caa583bdb3e7c9cc795.jpg | R-188-01.jpg | 0.994 | 0 | 174 | yes |
| roboflow_pangil\valid\images\N-250-01_jpg.rf.16ddf736658476c1c5f33172d99f542b.jpg | N-250-01.jpg | 0.998 | 1 | 166 | yes |
| roboflow_pangil\test\images\R-173-01_jpg.rf.6b46108c2a610c527628a94e04a67d1a.jpg | R-173-01.jpg | 0.997 | 0 | 163 | yes |
| roboflow_pangil\train\images\R-172-01_jpg.rf.eee03309b87b885551b1422d72d2d4e6.jpg | R-172-01.jpg | 0.930 | 13 | 163 | yes |
| roboflow_pangil\train\images\S-103-01_jpg.rf.9dee957fda0cf83f910a39439d96f81c.jpg | S-103-01.jpg | 0.997 | 0 | 160 | yes |
| roboflow_pangil\train\images\R-252-03_jpg.rf.94f1b61e8139c1124bba42c85f15d430.jpg | R-252-03.jpg | 0.895 | 13 | 159 | yes |
| roboflow_pangil\train\images\N-277-13_jpg.rf.4820ce41ed7628e3b30737eb71ec4e97.jpg | N-277-13.jpg | 0.892 | 7 | 155 | yes |
| roboflow_pangil\valid\images\R-06-01_jpg.rf.ce531d2736377f7ef3d93cf43187cfba.jpg | R-06-01.jpg | 0.996 | 1 | 153 | yes |
| roboflow_pangil\train\images\N-235-02_jpg.rf.4fdbd37174c04aec75358ccc74e1480d.jpg | N-235-02.jpg | 0.996 | 0 | 152 | yes |
| roboflow_pangil\train\images\N-107-01_jpg.rf.076e6ca52c880369e366f8a26b0dbee7.jpg | N-107-01.jpg | 0.928 | 8 | 151 | yes |
| roboflow_pangil\train\images\N-185-05_jpg.rf.6410c85c175e6406f9f5ca849d651185.jpg | N-185-05.jpg | 0.927 | 16 | 150 | yes |
| roboflow_pangil\train\images\R-75-01_jpg.rf.99c7106a9894515221a6a2036222bf5f.jpg | R-75-01.jpg | 0.997 | 0 | 147 | yes |
| roboflow_pangil\valid\images\R-42-02_jpg.rf.c290d8d067bd8d7caf4dd2c1185bb3b2.jpg | R-42-02.jpg | 0.997 | 0 | 147 | yes |

## 20 closest pairs by cosine

| v6 image | Sri Lankan photo | Cosine | dHash |
|---|---|---|---|
| roboflow_pangil\train\images\R-163-01_jpg.rf.7790d3c9058d9fca0082d76268efd948.jpg | R-163-01.jpg | 0.999 | 0 |
| roboflow_pangil\test\images\R-245-01_jpg.rf.04d4badfbbc4652ab205a02924fe739a.jpg | R-245-01.jpg | 0.999 | 0 |
| roboflow_pangil\train\images\R-257-02_jpg.rf.3bf635c13dd2d6b23e7bd7fc9d43f887.jpg | R-257-02.jpg | 0.999 | 0 |
| roboflow_pangil\valid\images\R-79-04_jpg.rf.59645364067a66f172da98dbd961c8b0.jpg | R-79-04.jpg | 0.998 | 0 |
| roboflow_pangil\train\images\S-49-01_jpg.rf.156eea0bfb07379cd1768af36ec67cd5.jpg | S-49-01.jpg | 0.998 | 0 |
| roboflow_pangil\train\images\R-78-01_jpg.rf.44ec876da0fd66c7bf6e3d2adc58f52b.jpg | R-78-01.jpg | 0.998 | 0 |
| roboflow_pangil\valid\images\R-64-01_jpg.rf.ebb92e3d73774e5f0c9a26d447b68fdb.jpg | R-64-01.jpg | 0.998 | 0 |
| roboflow_pangil\valid\images\N-235-03_jpg.rf.3b469d9eec88b21e58012247938fe330.jpg | N-235-03.jpg | 0.998 | 0 |
| roboflow_pangil\train\images\R-96-01_jpg.rf.d4e02fd7114c716f8e69491010dd7958.jpg | R-96-01.jpg | 0.998 | 0 |
| roboflow_pangil\train\images\R-172-01_jpg.rf.466fea693f1bce28d162996c5ac772a4.jpg | R-172-01.jpg | 0.998 | 0 |
| roboflow_pangil\train\images\R-31-02_jpg.rf.630597e28b1fbc2c47c20a2ac888d957.jpg | R-31-02.jpg | 0.998 | 0 |
| roboflow_pangil\valid\images\N-250-01_jpg.rf.16ddf736658476c1c5f33172d99f542b.jpg | N-250-01.jpg | 0.998 | 1 |
| roboflow_pangil\train\images\N-144-01_jpg.rf.49858489d672a37e173c0a0135ed0665.jpg | N-144-01.jpg | 0.998 | 0 |
| roboflow_pangil\valid\images\R-271-04_jpg.rf.0dc973e7530f91ca9166f46596e3f929.jpg | R-271-04.jpg | 0.998 | 0 |
| roboflow_pangil\train\images\S-49-03_jpg.rf.616845943cdc446ed451e56ab5ec10ca.jpg | S-49-03.jpg | 0.998 | 0 |
| roboflow_pangil\train\images\N-107-01_jpg.rf.c9a1c39c36457afcb6882df7ffeb8c11.jpg | N-107-01.jpg | 0.998 | 0 |
| roboflow_pangil\train\images\R-247-01_jpg.rf.73f686f59fd1e2c6b0018a2297c0c55c.jpg | R-247-01.jpg | 0.998 | 0 |
| roboflow_pangil\train\images\K-026-04_jpg.rf.25f9abd1670f25b8c626650b183446f9.jpg | K-026-04.jpg | 0.998 | 0 |
| roboflow_pangil\train\images\R-252-03_jpg.rf.ad7f5ca2f1293b22f47be31585a85cdd.jpg | R-252-03.jpg | 0.998 | 0 |
| roboflow_pangil\valid\images\R-176-01_jpg.rf.49fae39b5ec974c92547ef3d0405d4c6.jpg | R-176-01.jpg | 0.998 | 0 |

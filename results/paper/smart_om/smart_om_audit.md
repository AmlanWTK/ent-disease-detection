# SMART-OM: data check and patient overlap (part A, no training)

| Category | Photos found | Published |
|---|---|---|
| normal | 2145 | 2145 |
| variation | 179 | 179 |
| opmd | 125 | 125 |
| cancer | 20 | 20 |
| all | 2469 | 2469 |

- Files without a patient ID: 20 ({'cancer': 20}). Left out of the patient shares below and of part B.
- Patients found from the file names: 330 (number + suffix + location); IDs in the dataset's metadata sheet: 326; published 331.
- Groups used for the split by patient: 304 (people who share a number are kept together).
- Byte-identical files filed twice: 27 photos ({'normal + variation': 10, 'normal + opmd': 16, 'variation + opmd': 1}).
- Near-identical photos of two groups, to look at: 47; confirmed: 0; groups joined: 0.

Part B uses 2422 different photos: 2119 normal, 303 abnormal (178 variation, 125 OPMD). Photos per person: median 8, max 10. People with an abnormal photo: 150; with two or more: 104.

## The dataset authors' split procedure, repeated with 1,000 seeds

80:20 by image, stratified by category and region. Not the authors' exact split, which cannot be rebuilt.

| In the test part | Median | Range |
|---|---|---|
| test photos | 493.0 | 486 to 498 |
| test photos patient in training (%) | 99.6 | 97.9 to 100.0 |
| identical file in training and test | 9.0 | 1 to 17 |
| abnormal test photos | 60.0 | 55 to 64 |
| abnormal test photos with abnormal photo of same patient in training (%) | 75.4 | 45.8 to 91.8 |

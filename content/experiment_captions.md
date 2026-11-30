<!-- Appears in: Experiment section, under the caption types table. Write below this line. Leave empty to show nothing. -->
To investigate my hypothesis, I needed to isolate the effect of caption content on the organization of representation space. I did this by holding everything, like the architecture, training data, batch order, and initial weights, fixed and changing only the caption content between models. I used four caption types, where each type differs in what it describes; three of the caption types describe one image feature, either shape, color, or position, and the last caption type describes all three image features. For each of the caption types, I check whether each images nearest neighbors share mentioned and unmentioned image. If nearest neighbors share a feature, then it organizes representation space; if nearest neighbors do not share a feature, then it does not organize representation space. The interactive demo below uses 2D PCA to help visualize this.

A separate model is trained on each of the caption types. I also compare the models against an untrained baseline. Each model consists of an image encoder and a text encoder that are trained together with a contrastive loss. The following tables describe each encoder's architecture.

### Image encoder

| Layer | Operation | Output size |
|---|---|---|
| input | RGB image | 3 × 64 × 64 |
| conv1 | Convolution + ReLU | 32 × 32 × 32 |
| conv2 | Convolution + ReLU | 64 × 16 × 16 |
| conv3 | Convolution + ReLU | 128 × 8 × 8 |
| conv4 | Convolution + ReLU | 256 × 4 × 4 |
| output | Flatten, linear layer, scale to length 1 | 128 |

Sizes are channels × height × width. Each convolution uses a 4×4 kernel, stride 2 and padding 1.

### Text encoder

| Step | Operation | Output size |
|---|---|---|
| embedding | A learned vector for each word | 64 per word |
| average | Mean over the words in the caption | 64 |
| MLP | Linear, ReLU, linear | 128 |
| output | Scale to length 1 | 128 |

The vocabulary has 20 words, plus a padding token. Because I average over the caption, word order is ignored.

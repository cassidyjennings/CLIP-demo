<!-- Appears in: More results section, under the 'Final scores by layer' charts. Write below this line. Leave empty to show nothing. -->

These plots show the final scores evaluated after each layer. The evolution of the scores across layers shows how depth plays a factor in the final scores and how representations differ in each layer. Each line in a plot corresponds to a model and its score for that visual detail across layers.

In each of the plots, when a model's line is above the gray line, that means the detail organizes image representations in that model more than in the untrained network; alternatively, when a model's line is below the gray line, the detail organizes image representations less.

Generally, we see that distance from the gray line increases with depth. This suggests that training's effect on how images are organized is more pronounced in deeper layers. Each layer is seemingly building on the one before, and later representations become more useful and specific to the training task of contrastive learning.

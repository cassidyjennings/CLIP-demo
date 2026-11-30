<!-- Appears in: More results section, under the 'Scores during training' charts. Write below this line. Leave empty to show nothing. -->

These plots show how the model's scores changed as training progressed. Each of the plots show the training runs for seed 0, and every model starts from the same randomly initialized weights.

For shape and color, we see that the models trained on captions mentioning those details converged to a score of 1 at the output layer early in training, with the convergence for color happening quicker than for shape. Conversely, models trained on captions that didn't mention the plotted feature end at low scores for those features.
For position, the scores all start at 1.00 and stay very close to 1.00 across the epochs. The shape model exhibits a slight downward trend, reflecting that position was organizing image representations slightly less as training progressed.

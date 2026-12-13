# FlyReact: methods note for expert review

Draft, 30 November 2026. Not peer reviewed. Written so that people who know the fly visual system or the
Shiu et al. model can tell us where this is wrong.

## What it is

A hobby project that drives the whole-brain leaky integrate-and-fire model of Shiu et al. (2024, FlyWire v783,
138,639 neurons) with visual input derived from video, and looks at the giant-fiber escape pathway. It includes a
browser viewer and a JavaScript re-implementation of the model that runs in real time.

## Method

1. **Eye (our own design).** Video is reduced to a 40×30 grayscale grid at 60 Hz. Hassenstein-Reichardt detectors
   on neighbouring cells give ON and OFF motion in four directions per half-screen ("eye"). A detector modelled on
   LPLC2 (Klapoetke et al. 2017: outward motion in four arms at once) gives a looming signal.
2. **Mapping (our own design).** Each signal sets the Poisson input rate of every neuron of one cell type on one
   side: T4a-d and T5a-d (motion), LPLC2 and LC4 (looming), L1 and L2 (scene change); 15,848 neurons;
   rate = maxHz · x / (x + x50). All T4a neurons of one eye get the same rate: no retinotopy.
3. **Brain.** The Shiu et al. model unchanged in Brian2, three seeds per clip, 0.1 ms step. Readouts: giant fiber
   (DNp01), descending neurons, regional mean rates.
4. **Browser version.** The same equations in JavaScript with a 0.6 ms step. One detail was needed to match
   Brian2: synaptic input arriving while the target is refractory is dropped.

## Results

- **Controls.** Blank screen: silence. Random noise: giant fiber 139 Hz. Slow natural-statistics texture: 0 Hz.
- **Looming versus other motion** (giant-fiber spikes in 10 s, pair of neurons, three seeds): approaching dark
  disc 799-820, approaching bright disc about 690, the same disc receding 45-53, bar moving sideways 0, bar moving
  up about 64.
- **Silencing** (output synapses set to zero, one seed, approaching dark disc): intact 814, LC4 silenced 690,
  LPLC2 silenced 330, both 53. For busy gameplay footage the giant fiber keeps a third to a half of its rate with
  both silenced.
- **Lateralisation.** Looming shown to one eye only drives DNp02, DNp04 and DNp11 on that side only
  (18-40 Hz against 0 Hz on the other side); DNa02 is not lateralised.
- **Senses the model was validated on.** Sugar taste neurons (32, from the FlyWire annotations) at 150 Hz drive MN9
  at 76 Hz; adding bitter (42 neurons) reduces MN9 to 2 Hz; water alone gives 0 Hz.
- **Browser version against Brian2.** Approaching disc: 814 giant-fiber spikes (Brian2: 799-820). Gameplay: about
  7 % high.
- **Wiring check.** Positions of 12,244 T4/T5 neurons were estimated from skeleton arbors in the lobula plate (the
  four layers separate in depth). In 99 % of 176 LPLC2 neurons, the type-c (upward) inputs lie 24 µm dorsal of the
  type-d inputs, and the type-a inputs 13 µm medial of the type-b inputs.
- **Negative result.** With T4/T5 driven by local motion at those positions and no direct LPLC2/LC4 input, LPLC2
  fires at 0.14 Hz for the approaching disc (18 Hz with our detector) and an upward bar drives it more than an
  approaching disc, also at 10× and 100× input strength. Looming selectivity does not emerge from the wiring in
  this model.

## Known limitations

- The eye and the mapping are ours, not a published model of the fly eye. A screen half stands in for a whole eye.
- The model's giant fiber fires in sustained bursts (about 80 Hz); the real one fires one or two spikes per looming
  stimulus (von Reyn et al. 2014). Spike counts here are not escape probabilities.
- The LPLC2-over-LC4 ranking depends on our mapping and is not a claim about flies.
- Shiu et al. validated the model on feeding and grooming circuits, not vision.
- Silencing and wiring-only runs used one seed. Seed-to-seed variation in the main runs was 1-2 %.

## Questions we would value an answer to

1. Is silencing by zeroing output synapses, on neurons that we also drive directly, a meaningful experiment in
   this model, or is it circular?
2. Is there a published table assigning FlyWire T4/T5 neurons to visual columns, and to directions in visual
   space? Our lobula-plate estimate cannot say which end of the short axis looks forward.
3. Is the failure of the wiring-only test expected from a linear point-neuron model of LPLC2, or does it point to a
   mistake in our input (too sparse, wrong scale, wrong retinotopy)?
4. Water taste neurons give no MN9 response in our runs, while the original paper reports one. Did we pick the
   wrong neurons (FlyWire annotation sub-class "water", LB3a)?
5. Are DNp02, DNp04 and DNp11 a reasonable readout of the side of a looming threat?

## References

Dorkenwald et al., Nature 634, 124-138 (2024). Schlegel et al., Nature 634, 139-152 (2024). Shiu et al., Nature
634, 210-219 (2024). Klapoetke et al., Nature 551, 237-241 (2017). von Reyn et al., Nat. Neurosci. 17, 962-970
(2014). von Reyn et al., Neuron 94, 1190-1204 (2017). Ache et al., Curr. Biol. 29, 1073-1081 (2019). The last two
were read as abstracts only.

Code: pipeline/ and viewer/ in this repository; experiments in pipeline/experiments/.

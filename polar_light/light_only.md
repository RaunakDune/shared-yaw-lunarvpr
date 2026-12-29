# A stricter control: the same places with a Sun that never moves

Written after the tests of [plan.md](plan.md) and before the two networks below were trained.

The control network `n3.pt` learned from new and old pictures of one visit. The light did not change between them, but neither did the camera place. It was also trained on all 84 groups of close ground from the start, while `n2.pt` began with 30 groups and got the others as they were finished. Its deficit against `n2.pt` can therefore not be put down to the light alone.

Two more networks at 224 pixels separate the light from the camera. Both start from the same weights as `n2.pt`, take 2,000 steps with the same shares of the training sets, use the same random seed (1) and see all 84 groups from the start.

- **Moving Sun**, `n6.pt`: the pictures of `n2.pt`.
- **Still Sun**, `n7.pt`: the same places, camera places, aims, exposures and noise, rendered again with the Sun of the first visit in all three visits ([box_still.py](box_still.py)). Only the light differs between the two sets of pictures.

**Outcome.** New near ground with the lamp moved, `n6.pt` less `n7.pt`: the change of light in training is held responsible if the 95% interval lies above 0. The same difference is reported for POLAR Traverse, LunaPolaris, the 66 Artemis stations and the laboratory sandboxes. Other networks have been scored on all these tests before, so this is a check of the cause and no new confirmation. The choice of networks stays as it is.

Added after the run: the results are in [after.txt](after.txt) and in the [report](README.md#effect-of-the-light-alone). The two sets of pictures were rendered by the same program and the first visits are identical. Hashes of the networks:

- `n6.pt` 1c68709257c1c07ff5e4a34bfac4e252c241e660aaa5a32e8273c202d26214e2
- `n7.pt` b1d5502ffdfefd6539c91fe0ec70fd586def1429382839eae286ac96f7b87e4a

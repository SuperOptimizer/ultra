# Questions for the Vesuvius Challenge organisers (3D Ink Detection Prize)

Draft. Not sent. Each answer changes what ultra may do, so the sooner these go out the better.

1. **Window size.** The rule caps the inference crop at 2.5 mm per side. Is the training window size unconstrained?
   We plan one fixed inference window of 264×264×264 voxels on every scroll (2.28 mm at 8.64 µm, 2.47 mm at 9.362 µm).

2. **Empty crops.** Our model returns zero for a crop whose voxels are all zero (masked air), without running the
   network. This uses only the crop itself. Is that acceptable as part of "one model, one set of settings"?

3. **Fragment label provenance.** For PHerc0343P and PHerc0500P2: how were the published front-surface meshes and
   the `inklabels` images made? Specifically, was any model that saw a reserved region (the highest-z third of a
   Grand Prize volume) involved in producing either? We use the mesh only to place infrared labels during training.

4. **Self-training.** May a model be trained on its own predictions over non-reserved regions (other scrolls, and the
   lower two thirds of the Grand Prize volumes), given that no reserved data and no outside model is involved?

5. **Training-data licence.** Our training samples are crops of CC BY-NC 4.0 fragment scans with registered labels.
   Is releasing them under CC BY-NC 4.0 sufficient for "publicly released under an open license"?

6. **Reserved boundary.** Is the reserved region `z ≥ ceil(2·Z/3)` of the listed volume's level-0 z extent? How is
   the boundary rounded, and does it include any margin?

7. **Viewing.** During development we render our 3D predictions through published meshes to look at them. The model
   itself never sees a mesh. We read the rules as allowing this ("You may run your model on them during
   development"); please confirm.

8. **Per-scan preprocessing.** May a volume be preprocessed as a whole before the model sees crops of it, for
   example a fixed intensity mapping per scan whose numbers come from the scan's public metadata or from its
   non-reserved lower two thirds, applied by the same procedure to every scroll and published with the code? Or must
   everything the model receives be computable from the single raw crop of at most 2.5 mm?

9. **Which end is the reserved third.** The open-data index marks each volume with `z_direction_is_top_to_bottom`
   (true for PHerc0211, 0358, 0826, 1545, 1447; false for 0191, 0257, 0813, 0268, 0800, 1218; unset for 0125 and
   1203). Is the reserved "top third" the highest-z third of the published volume in every case, or the physical
   top of the scroll, which would be the lowest-z third where that flag is true? We currently reserve the highest-z
   third everywhere and train on no scroll data.

10. **How the fragment ink labels were made.** For PHerc0343P, PHerc0500P2 and PHerc0009B: were the published
    `inklabels` drawn from the infrared photographs, or over CT renders or model predictions? On PHerc0343P the
    published infrared image and the label disagree by 0.3 to 0.7 mm per letter. Are infrared photographs at better
    than the 70 um per pixel of the multispectral set available, or an infrared image registered to a mesh?

Resolved without asking: reviewer hardware (the organisers will run on Blackwell; ultra targets RTX Blackwell only).

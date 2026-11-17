# CircularNet

**CircularNet** is a collection of open-source computer vision models, inference
pipelines, and tools built by Google for material recognition, waste sorting,
and circular economy analytics.

## Sub-projects

| Directory                                                                       | Description       |
| :------------------------------------------------------------------------------ | :---------------- |
| [`pet-bottle-grade-classification/`](pet-bottle-grade-classification/README.md) | Two-stage         |
:                                                                                 : conveyor-belt     :
:                                                                                 : computer vision   :
:                                                                                 : pipeline          :
:                                                                                 : combining RF-DETR :
:                                                                                 : instance          :
:                                                                                 : segmentation,     :
:                                                                                 : ByteTrack         :
:                                                                                 : multi-object      :
:                                                                                 : tracking (with    :
:                                                                                 : optional          :
:                                                                                 : phase-correlation :
:                                                                                 : belt motion       :
:                                                                                 : compensation),    :
:                                                                                 : and DINOv3        :
:                                                                                 : ViT-L/16          :
:                                                                                 : classification to :
:                                                                                 : grade PET bottles :
:                                                                                 : into food-grade   :
:                                                                                 : (**accept**) vs.  :
:                                                                                 : **reject**        :
:                                                                                 : categories.       :

## Related Resources

*   **CircularNet Model Checkpoints & TF Model Garden Project:**
    [Waste Identification ML (`tensorflow/models`)](https://github.com/tensorflow/models/tree/master/official/projects/waste_identification_ml)

## License

Unless otherwise noted, all original code in this repository is licensed under
the [Apache License 2.0](LICENSE). External model weights and third-party
backbones (such as Meta's DINOv3) are subject to their respective upstream
licenses as documented in each sub-project.

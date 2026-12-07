name: New Model Adapter Request
description: Request or propose a new model or adapter
title: "[Model]: "
labels: ["model-adapter"]
body:
  - type: input
    id: library
    attributes:
      label: Library / Model Name
    validations:
      required: true
  - type: checkboxes
    id: capabilities
    attributes:
      label: Capabilities
      options:
        - label: Univariate
        - label: Multivariate
        - label: Past covariates
        - label: Future covariates
        - label: Static features
        - label: Probabilistic / Quantiles

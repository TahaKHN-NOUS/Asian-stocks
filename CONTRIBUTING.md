# Contributing

Keep pricing, simulation and plotting separate. Pass financial parameters
explicitly and document every fixing convention. Use uniform-only random
draws for the study, and keep the pilot independent of the pricing sample.

Run `python -m unittest discover -v` before proposing changes. Numerical
changes also need a fresh full study, independent result validation, and an
updated results note. Do not replace a difficult endpoint with a small
positive value or hide rare-event limitations behind a zero standard error.
Preserve the original files and team attribution.

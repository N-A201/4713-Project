CS 4713 final project code - Nabil Ahmed, Alan Antony

Poison Frogs attack (Shafahi et al. 2018) vs. sphere/slab defense (Steinhardt et al. 2017)
on CIFAR-10 dog vs frog, using frozen ResNet-18 features. This is our own implementation,
not the authors.

our runs used a JPEG copy of CIFAR-10 (--source jpeg) and timm ResNet-18 weights
because the official downloads didn't work for us. datadep_defense.py was rewritten after
the Dec 7 run and hasn't been rerun yet.

Files:
  code/      attack.py (poison crafting), defense.py (sphere/slab filters), evaluate.py,
             neighbors.py, datadep_defense.py, prepare.py, common.py, figures.py,
             report_figures.py
  results/   saved results (JSON), logs, and figures used in the report and slides

Authors' original code (for reference)
  Poison Frogs: https://github.com/ashafahi/inceptionv3-transferLearn-poison
  Certified defenses: http://bit.ly/gt-datapois

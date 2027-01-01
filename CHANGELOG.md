# Changelog

## 0.3.2

* Module 4: corrected the explanation of temperature changes in NVE. Melting
  raises the potential energy and lowers the temperature; the earlier text said
  the opposite. The module now also shows the NVE energy balance.
* Every module: a prediction prompt with an optional text field before the
  simulation. The text is not stored or graded.
* Module 6: new state "Liquid argon, 85 K" with measured g(r) values from neutron
  diffraction beside the simulated ones. The state formerly called "gas" is now
  called "dilute fluid", because it lies above the critical temperature.
* Modules 1, 3 and 4: the limits of the model are stated in the text.
* Comments in `modilab/core.py` and `modilab/analysis.py` explain the physics and
  the algorithms and point to the module in which each concept is taught.
* Fixed: the display units lost their visible selection after a language change.
* `scripts/reproduce_paper_numbers.py` repeats every run with ten random seeds and
  reports the mean and standard deviation.
* 59 automated tests (43 before).

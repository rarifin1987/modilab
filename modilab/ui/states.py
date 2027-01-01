"""Density and temperature (reduced units) of the states used in Module 6.

The third state is named "dilute fluid", not "gas": T* = 1.5 lies above the
critical temperature of the Lennard-Jones fluid, so no liquid-gas transition
exists at this temperature and the word "gas" would be misleading.
"""

STATES = {
    2: {"solid": (0.90, 0.30), "liquid": (0.75, 1.00), "dilute": (0.10, 1.50)},
    3: {"solid": (1.00, 0.50), "liquid": (0.80, 1.00), "dilute": (0.05, 1.50)},
}

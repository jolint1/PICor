=========
Changelog
=========

Unreleased
==========

- **Behaviour change:** labels of the same nominal mass (e.g. '2C13' and
  '1S34') that are not resolved at the given resolution now raise a
  ValueError, in plain mode too. 1.2.1 corrected them as two species (plain
  mode: without any check; resolution mode: with a warning), which counts the
  same peak twice. In plain mode such label sets need ``resolution``.
- Labels of identical composition written differently ('1C13 1N15' and
  '1N15 1C13') are refused.
- Merged channels 'A|B': one column for a peak of several compositions; the
  sum is corrected, '(lower)'/'(upper)' columns give its range over all splits.
- ``resolution`` defaults to ``None`` (60000 with overlap correction, as before);
  the CLI accepts ``--resolution`` and ``--mz-calibration`` without ``-r``.
- Tracer purity (``purity``, CLI ``--purity C13=0.99``): a number per tracer or
  the full isotope vector of the certificate. Corrected values are then the
  amounts of molecules whose labelled positions come from the tracer.
- Solvers (``solver``, CLI ``--solver``): ``substitution`` (1.2.1, default
  without purity), ``exact`` (numpy.linalg.solve) and ``nnls`` (non-negative
  least squares, default with purity). Without purity all results are
  bit-identical to before.

Version 1.2.1
=============

- Fixed pandas SettingWithCopyWarning in isotope correction


Version 1.2.0
=============

- Fixed issues related to charge warnings
- added proper handling of the pd.NA objects
- Fix pandas droplevel error
- Fix future and deprecated warnings


Version 1.1.0
=============

- Add Python 3.10 compatibility
- Fix pandas droplevel error
- Fix future and deprecated warnings


Version 1.0.0
=============

Release of version used in article published in Analytical and Bioanalytical Chemistry.


Version 0.6.2
=============

- Add logging level parameter to calc_isotopologue_correction
- Add --verbose CLI parameter to get correction factors
- Increase resolution correction performance


Version 0.6.1
=============

- fixes a bug with the resolution correction for certain cases:
  In some configurations the mass difference between different labeled species
  resulted in a combinatoric explosion causing calculations to run almost for ever.
- cutoff value for the calculation was introduced and is currently set to 5.

Version 0.6.0
=============

- Change calc_isotopologue_correction interface. Either molecule name or
  molecule formula or charge is now acceptable
- Fix resolution correction
- Resolution correction now corrects for all isotopes in molecule
- All isotopes specified in isotopes_file are now allowed as label

Version 0.5.0
=============

- Refactor code: Introducing MoleculeInfo class

Version 0.4.1
=============

- Add more test to reach 100% test coverage

Version 0.4.0
=============

- Expand README
- Add CLI interface callable by `picor -h`

Version 0.3.3
=============

- Fix compatibility with python 3.6 and 3.7

Version 0.3
===========

- Change name to PICor
- Change package structure based on PyScaffold

Version 0.2
===========

- Add resolution correction  

Version 0.1
===========

- FIX: Nasty bug in transition probability calculations

=====================
desitarget Change Log
=====================

5.6.1 (unreleased)
------------------

* Add Gaia scraping/conversion tools for DR4 [`PR #919`_]. Includes:
    * Instructions for downloading new .parquet DR4 files from the web.
    * Function to efficiently convert .parquet files to .csv files.
    * Update columns to only preserve those in the Gaia DR4 data model.
    * Minor changes when converting Gaia DR4 .csv files to FITS format.
* Add optional kwarg to restore pre 5.5.0 MWS_UFD behavior [`PR #918`_].

.. _`PR #918`: https://github.com/desihub/desitarget/pull/918
.. _`PR #919`: https://github.com/desihub/desitarget/pull/919

5.6.0 (2026-11-02)
------------------

* Clarify secondary target docs location in targetmask.yaml [`PR #916`_].
* Update the SKYBRICKS_DIR to point at v5 instead of v3 [`PR #915`_].
* Allow `BACKUP` Targets of Opportunity [`PR #900`_]:
    * Introduces special attributes for observing conditions and
      priorities for the `BRIGHT_TOO_LOP`/`HIP` targeting bits.
    * Then special cases these attributes in :func:`ToO.py`.

.. _`PR #900`: https://github.com/desihub/desitarget/pull/900
.. _`PR #915`: https://github.com/desihub/desitarget/pull/915
.. _`PR #916`: https://github.com/desihub/desitarget/pull/916

5.5.0 (2026-09-25)
------------------

* Fix bugs and omissions when targeting from DR11 [`PR #913`_]. Includes:
    * Actually target MWS objects by detecting Gaia Data Release 3.
        * And any future Gaia Data Release.
    * Make `MWS_FAINT` a primary target class.
    * Detect zeros in certain columns that were previously NaNs.
    * Turn off masking using the `RESOLVED` flag.
        * Recovers ~0.8 sq. deg. in the region of MW dwarf spheroidals.
    * Allow adding only NEW targets to MTLs (to add the new MWS targets).
    * Turn off reprocessing of MTLs, which is broken as of the 1b era.
* Fix the copy-paste error when asssinging NOBS for UFDs [`PR #911`_].
* Fix the copy-paste error when targeting M33 center [`PR #910`_].
* Fix ``desitarget.io.write_mtl`` raising a misleading "Multiple data
  releases" ``TypeError`` for single-DR inputs under numpy >= 2.4
  [`PR #909`_].
* Update LyA decisions for 1a tiles in the 1b era [`PR #904`_]. Includes:
    * Update function that changes visits for QSO targets from 4->6.
        *  Now only updates targets that haven't YET been changed to 6.
    * 1a ELGs that the MTL code finds are LyA QSOs now get 6 visits, too.
    * And, such ELGs will now reach the DONE priority (2) after 6 visits.
    * Decrement QSOs that turn out to be low-z to only have 2 visits.
    * Allow different Data Releases in a single ledger by default.
* Fix operationally harmless uninitialized MTLs; add tests [`PR #903`_].

.. _`PR #903`: https://github.com/desihub/desitarget/pull/903
.. _`PR #904`: https://github.com/desihub/desitarget/pull/904
.. _`PR #909`: https://github.com/desihub/desitarget/pull/909
.. _`PR #910`: https://github.com/desihub/desitarget/pull/910
.. _`PR #911`: https://github.com/desihub/desitarget/pull/911
.. _`PR #913`: https://github.com/desihub/desitarget/pull/913


5.4.1 (2026-09-17)
------------------

* Fix tests that wrote to the current directory instead of a tempdir,
  so that tests pass on a read-only filesystem [`PR #901`_].
* Python 3.14 support: Update multiprocessing to use fork instead of
  forkserver [`PR #898`_].

.. _`PR #898`: https://github.com/desihub/desitarget/pull/898
.. _`PR #901`: https://github.com/desihub/desitarget/pull/901


5.4.0 (2026-08-24)
------------------

* Add a minimal tiles-main.ecsv file for use by test_qa.py [`PR #897`_].
    * So that the DESI_SURVEYOPS snapshot doesn't need to be downloaded.
* Update github test config for healpy/numpy compatibility and
  robustness to unavailable data.desi.lbl.gov [`PR #896`_].
* Import desimodel only if needed in io.py [`PR #894`_].
* Propagate arguments to reproduce buggy MTL loading [`PR #891`_].
* Increase the number of ToOs ingested each night [`PR #874`_].
    * Incidentally updates coverage tests to more recent numpy version.

.. _`PR #874`: https://github.com/desihub/desitarget/pull/874
.. _`PR #891`: https://github.com/desihub/desitarget/pull/891
.. _`PR #894`: https://github.com/desihub/desitarget/pull/894
.. _`PR #896`: https://github.com/desihub/desitarget/pull/896
.. _`PR #897`: https://github.com/desihub/desitarget/pull/897

5.3.0 (2026-07-06)
------------------

* Update MTL loop for secondary `BACKUP` ledgers [`PR #890`_]. Includes:
    * Add `BACKUP` as an option for processing secondary MTLs.
    * Handle an endianness bug in newer versions of numpy/astropy.
    * Restore the :func:`ledger_overrides` function.
    * Add `BRIGHT1B` and `DARK1B` as options for override ledgers.

.. _`PR #890`: https://github.com/desihub/desitarget/pull/890

5.2.0 (2026-06-09)
------------------

* Make target/sky subpriorities depend on Data Release [`PR #888`_].

.. _`PR #888`: https://github.com/desihub/desitarget/pull/888

5.1.0 (2026-06-04)
------------------

* Final updates to run targeting files on DR11 [`PR #887`_]. Includes:
    * New `RELEASE` number/schema for `SAFE` / `BAD_SKY` skies.
        * They now get assigned a release number of `RELEASE`//1000.
        * But only if `RELEASE`//1000 > 10 for backward compatibility.
        * Prevents `TARGETID` duplication with DR9 `SAFE` locations.
        * As `SAFE` / `BAD_SKY` skies used to receive `RELEASE==0`.
    * Update supplemental skies to use Gaia DR3.
        * This guarantees `SKY` targets won't duplicate a DR9 `TARGETID`.
    * Add gnu parallel for supplemental skies in bundling function.
    * Functionality to only add DR11 targets to MTLs in DR11 bricks.
    * New code to turn off DR9 targets in DR11 bricks.
* Update the default set of imaging mask bits for DR11 [`PR #886`_]:
    * Now always include new `RESOLVED`, `MCLOUDS` and `WISE_GAIA` bits.

.. _`PR #886`: https://github.com/desihub/desitarget/pull/886
.. _`PR #887`: https://github.com/desihub/desitarget/pull/887

5.0.0 (2026-05-28)
------------------

* Update code to process targets and skies from DR11 [`PR #885`_]:
    * Mostly handles updates to the DR11 imaging data model.
    * In particular, adds new `RELEASE` numbers for DR11/south.
    * Also updates the FITS extension from which the blob maps are read.
    * And adds some slurm scripts to improve batching using GNU parallel.
* Correct the concatenation of MTL ledgers in read_mtl_in_hp [`PR #884`_].
* Catch further reprocessing bugs related to `PR #879`_ [`PR #882`_]:
    * `PR #879`_ worked as buggy tiles were batched with other tiles.
    * For individual buggy `1B` tiles, reprocessing can still fail.
    * This PR catches 2 new corner cases for such individual tiles.
    * The case caught in `PR #879`_.
    * The case for which a `1B` tile contains no secondary targets.
* Add code to make a DR9/DR11 bricks file [`PR #881`_].

.. _`PR #881`: https://github.com/desihub/desitarget/pull/881
.. _`PR #882`: https://github.com/desihub/desitarget/pull/882
.. _`PR #884`: https://github.com/desihub/desitarget/pull/884
.. _`PR #885`: https://github.com/desihub/desitarget/pull/885

4.7.2 (2026-04-29)
------------------

* Revert ToO changes between desitarget/4.5.0 and 4.6.0 [`PR #880`_].
    * This will allow a single tag for both ToO and MTL updates.
* Catch reprocessing bug where 1B tile list can change size [`PR #879`_].
    * The input tile list can be bigger than the output tile list.
    * This is because not every 1B tile changes a 1A target.
    * Notably M31 BRIGHT1B tiles which don't overlap any BRIGHT tiles.
    * We don't write any tile information when `ext=True` anyway.

.. _`PR #879`: https://github.com/desihub/desitarget/pull/879
.. _`PR #880`: https://github.com/desihub/desitarget/pull/880

4.7.1 (2026-04-23)
------------------

* Catch case where NUMOBS_MORE drops to -1 for LyA quasars [`PR #878`_].

.. _`PR #878`: https://github.com/desihub/desitarget/pull/878

4.7.0 (2026-04-20)
------------------

* Add new, `main4` secondary targets [`PR #877`_]. Includes:
    * Add `BRIGHT1B` and `DARK1B` secondary targets.
    * Allow and add `BACKUP` secondary targets.
    * Add `DARK` and `BRIGHT` targets for the new DR11 imaging area.
        * Likely include by adding `1B` targets to `DARK`/`BRIGHT` tiles.
	* See related `fiberassign` `issue #503`_.
    * Facilitate running the MTL loop for secondary 1B targets.
        * Notably if we've already observed corresponding primary tiles.
    * Also includes new routines to make "lightweight" Gaia files.
        * These files can be used for fast matching to bright stars.
        * Routines to read and match to the lightweight files also added.
        * Can be used to flag secondaries that are close to bright stars.
* Circumvent warnings when running with Python >3.12 [`PR #870`_].
    * Should address `issue #865`_ and `issue #866`_.

.. _`issue #503`: https://github.com/desihub/fiberassign/issues/503
.. _`issue #865`: https://github.com/desihub/desitarget/issues/865
.. _`issue #866`: https://github.com/desihub/desitarget/issues/866
.. _`PR #870`: https://github.com/desihub/desitarget/pull/870
.. _`PR #877`: https://github.com/desihub/desitarget/pull/877

4.6.0 (2026-01-30)
------------------

* Spin currently observable ToOs off into a smaller file [`PR #872`_].

.. _`PR #872`: https://github.com/desihub/desitarget/pull/872

4.5.0 (2025-12-16)
------------------

* Allow HI priority FIBER ToOs with minimal oversight [`PR #869`_].

.. _`PR #869`: https://github.com/desihub/desitarget/pull/869

4.4.0 (2025-11-24)
------------------

*Note*: There are no significant code changes compared to 4.3.0.
The only changes are package metadata to support :command:`pip`
installation, etc. This tag the first version of desitarget to `appear on PyPI`_.

* Final preparation of package metadata for upload to PyPI [`PR #868`_].
* Add ``pyproject.toml`` file and update other top-level files [`PR #864`_].

.. _`appear on PyPI`: https://pypi.org/project/desitarget/4.4.0/
.. _`PR #864`: https://github.com/desihub/desitarget/pull/864
.. _`PR #868`: https://github.com/desihub/desitarget/pull/868

4.3.0 (2025-11-04)
------------------

* Set up the capability to veto targets dynamically in svn [`PR #863`_].
    * Initially for the M31 BRIGHT1B program.
* Smarter read/merge of files with different data models [`PR #861`_].
    * This deprecates [`PR #860`_].
    * We don't actually need to merge the M31 and C-19 stream programs.
    * Tiles can touch *HEALPixels* in these disparate programs...
    * ...but can ever touch *targets* from both of these programs...
    * ...as the programs are so widely separated on the sky.
    * So, we can allow a read of both programs with careful checks on...
    * ...whether *targets* are touched by a tile/HEALPixel rather than...
    * ...whether *HEALPixels* are touched by a tile/HEALPixel.
    * This PR is also backward-compatible, where [`PR #860`_] was not.

.. _`PR #861`: https://github.com/desihub/desitarget/pull/861
.. _`PR #863`: https://github.com/desihub/desitarget/pull/863

4.2.0 (2025-10-08)
------------------

* Version 4.2.0 was deprecated by [`PR #861`_] and should never be used!!
* Allow target files with different data models to be read [`PR #860`_].
    * Combined in a HEALPixel or a tile.
    * But only for the very special case of M31-like target files.

.. _`PR #860`: https://github.com/desihub/desitarget/pull/860

4.1.1 (2025-10-06)
------------------

* Extend [`PR #858`_] to also read override ledgers [`PR #859`_].

.. _`PR #859`: https://github.com/desihub/desitarget/pull/859

4.1.0 (2025-09-29)
------------------

* Update :func:`read_one_mtl_ledger` to read gzipped files [`PR #858`_].
* Add the BRIGHT1B targets for the C-19 stream in the SGC [`PR #857`_].

.. _`PR #857`: https://github.com/desihub/desitarget/pull/857
.. _`PR #858`: https://github.com/desihub/desitarget/pull/858

4.0.0 (2025-09-19)
------------------

* Fix ordering bug when reading two MTL ledgers [`PR #856`_].
    * Note that this fix is not backwards compatible.
    * Specifically for the :func:`io.read_two_mtl_ledgers` function.
* Set ``SKYHEALPIXS_DIR`` in etc/desitarget.module [`PR #853`_].

.. _`PR #853`: https://github.com/desihub/desitarget/pull/853
.. _`PR #856`: https://github.com/desihub/desitarget/pull/856

3.6.1 (2025-08-11)
------------------

* 3.6.0 facilitated combining M31 targets and calibrations [`PR #851`_].
    * But these can't be combined in the MTLs as they have different DRs.
    * This PR allows mixed DRs for MTLs when M31 targets are present.

.. _`PR #851`: https://github.com/desihub/desitarget/pull/851

3.6.0 (2025-08-08)
------------------

* Add BACKUP standards to the BRIGHT1B M31/M33 target files [`PR #850`_].

.. _`PR #850`: https://github.com/desihub/desitarget/pull/850

3.5.0 (2025-08-07)
------------------

* Code to generate BRIGHT1B M31/M33 targets and update MTLs [`PR #849`_].

.. _`PR #849`: https://github.com/desihub/desitarget/pull/849

3.4.2 (2025-07-21)
------------------

* Another bug fix related to `PR #845`_ [`PR #848`_].
    * Reprocessed quasars can have two UNOBS entries in a ledger.

.. _`PR #848`: https://github.com/desihub/desitarget/pull/848

3.4.1 (2025-07-21)
------------------

* Bug fix related to `PR #845`_ [`PR #847`_].
    * The code crashed for MTLs that don't contain any quasars.
    * As it didn't know how to append zero information to a ledger.

.. _`PR #847`: https://github.com/desihub/desitarget/pull/847

3.4.0 (2025-07-21)
------------------

* Facilitate running MTL updates for the BACKUP program [`PR #846`_].
* Change LyA decisions for DESI 1B phase [`PR #845`_].
    * Include function to add 2 observations for every LyA QSO.
        * Also sets priority for these QSOs to most recent LyA-like one.
    * MTL logic sets 6 observations for ELG targets that are LyA QSOs.
        * And sets priority to just below a QSO target that is a LyA QSO.
	* Introduces new priority level `LY_1B_ELG`.

.. _`PR #845`: https://github.com/desihub/desitarget/pull/845
.. _`PR #846`: https://github.com/desihub/desitarget/pull/846

3.3.0 (2025-06-21)
------------------

* Expand program string in mtl-done file to allow BRIGHT1B [`PR #843`_].
* Add numpy 2 compatibility; remove mockmaker.py/lyazcat.py [`PR #838`_].

.. _`PR #838`: https://github.com/desihub/desitarget/pull/838
.. _`PR #843`: https://github.com/desihub/desitarget/pull/843

3.2.0 (2025-06-08)
------------------

* This is the last tag that will include mockmaker.py and lyazcat.py.
* Update BRIGHT1B data model to better match DARK1B [`PR #842`_].

.. _`PR #842`: https://github.com/desihub/desitarget/pull/842

3.1.0 (2025-06-05)
------------------

* Finalize target files, initial MTL creation for BRIGHT1B [`PR #841`_].
* Add target selection for streams and dSphs for BRIGHT1B [`PR #835`_].
    * Also updates :func:`mtl.check_archiving()` for 1B ledger checks.

.. _`PR #835`: https://github.com/desihub/desitarget/pull/835
.. _`PR #841`: https://github.com/desihub/desitarget/pull/841

3.0.0 (2025-04-25)
------------------

* No code changes, moving to 3.0.0 to tag first 1B targets.

2.9.0 (2025-03-14)
------------------

Major:

* Implement multi-MTL procedure for DESI 1B [`PR #833`_]

Minor:

* Fix installation when using desiutil/3.5.0, dropping support of
  `python setup.py test` as a side-effect [`PR #832`_]
* Update readthedocs configuration [`PR #834`_]

.. _`PR #832`: https://github.com/desihub/desitarget/pull/832
.. _`PR #833`: https://github.com/desihub/desitarget/pull/833
.. _`PR #834`: https://github.com/desihub/desitarget/pull/834

2.8.0 (2024-08-23)
------------------

* Implement multi-MTL procedure for DESI 1B [`PR #833`_].
    * New dark-time targets for DESI 1B.
    * New ledger types for DARK1B and BRIGHT1B.
    * Update :func:`io.read_mtl_ledger()` to handle two sets of ledgers.
    * Upate readers that wrap :func:`io.read_mtl_ledger()`.
    * Add `HIGHEST`/`WANTED`/`CONTAINS` columns in multi-MTL mode.
    * MTL loop updates Main Survey *and* 1B ledgers for 1B tiles.
* Attempt to fix coverage tests [`PR #831`_]
    * Didn't appear to fully work, but partial progress so merged.
* Fix `pkg_resources`/`scipy.ndimage`/`pytest` deprecations [`PR #829`_].
* Change match routines to test input arrays for duplicates [`PR #828`_].
    * Addresses `issue #811`_.
* Add `GAIA_` prefix to `PHOT_*_MEAN_MAG` column names [`PR #827`_].
    * So GD1/streams files conform to downstream data model.
* Module file removed vars that are now defined in desimodules:
  DUST_DIR, QN_MODEL_FILE, SQ_MODEL_FILE [`PR #826`_].
* Add different Table reader options to mtl.update_ledger() [`PR #825`_].
    * Augments `PR #822`_.
* Add function to check format of secondary target files [`PR #824`_].
* When resolving, only set bits for northern cuts/imaging [`PR #823`_].
    * And, similarly, for southern cuts in southern imaging.
    * Addresses `issue #821`_.
* Allow different Table reader options when reading MTLs [`PR #822`_].
    * Addresses `issue #818`_.
* Function to match RA/Dec positions to Main Survey targets [`PR #820`_].
* Bump astropy from 5.0 to 5.3.3 (dependabot) [`PR #815`_].
* Add the GD1 dark matter streams program [`PR #814`_].
  * Substantial new code in the `streams` directory.
  * Addresses `issue #812`_.
  * General unit tests fixes, including one introduced in `PR #823`_

.. _`issue #811`: https://github.com/desihub/desitarget/issues/811
.. _`issue #812`: https://github.com/desihub/desitarget/issues/812
.. _`PR #814`: https://github.com/desihub/desitarget/pull/814
.. _`PR #815`: https://github.com/desihub/desitarget/pull/815
.. _`issue #818`: https://github.com/desihub/desitarget/issues/818
.. _`PR #820`: https://github.com/desihub/desitarget/pull/820
.. _`issue #821`: https://github.com/desihub/desitarget/issues/821
.. _`PR #822`: https://github.com/desihub/desitarget/pull/822
.. _`PR #823`: https://github.com/desihub/desitarget/pull/823
.. _`PR #824`: https://github.com/desihub/desitarget/pull/824
.. _`PR #825`: https://github.com/desihub/desitarget/pull/825
.. _`PR #826`: https://github.com/desihub/desitarget/pull/826
.. _`PR #827`: https://github.com/desihub/desitarget/pull/827
.. _`PR #828`: https://github.com/desihub/desitarget/pull/828
.. _`PR #829`: https://github.com/desihub/desitarget/pull/829
.. _`PR #831`: https://github.com/desihub/desitarget/pull/831
.. _`PR #833`: https://github.com/desihub/desitarget/pull/833

2.7.0 (2023-12-05)
------------------

* Option to write all columns for Gaia DR3 FITS files [`PR #809`_].
    * Also adds a new higher-priority bit for the BACKUP DIB program.
* Add check that archived tiles match tiles-specstatus file [`PR #808`_].
* Reproducible output from :func:`io.read_targets_in_hp()` [`PR #806`_].
* Option to read subset of columns from HEALPix-split MTLs [`PR #805`_].
    * Specifically in :func:`io.read_mtl_in_hp()`.
    * Addresses `issue #802`_.
    * Partial fix for `issue #804`_.
    * Also address some deprecation warnings.

.. _`issue #802`: https://github.com/desihub/desitarget/issues/802
.. _`issue #804`: https://github.com/desihub/desitarget/issues/804
.. _`PR #805`: https://github.com/desihub/desitarget/pull/805
.. _`PR #806`: https://github.com/desihub/desitarget/pull/806
.. _`PR #808`: https://github.com/desihub/desitarget/pull/808
.. _`PR #809`: https://github.com/desihub/desitarget/pull/809

2.6.1 (2023-08-23)
------------------

* Fix bug where empty override MTLs can alter data types [`PR #803`_].
* Updates to run targets for Legacy Surveys DR10 [`PR #801`_]. Includes:
    * Add `RELEASE` number of `10000` (a "southern" release).
    * DR10 has `REF_CAT == 'GE'` for Gaia EDR3 instead of `'G2`.
    * Update data model to reflect altered columns in DR10.
    * Parse both `drXX` and `drX` strings in output filenames.

.. _`PR #801`: https://github.com/desihub/desitarget/pull/801
.. _`PR #803`: https://github.com/desihub/desitarget/pull/803

2.6.0 (2022-12-08)
------------------

* Updates to run random catalogs for Legacy Surveys DR10 [`PR #800`_].
    * Also stop applying override ledgers once ``NUMOVERRIDE`` is zero.
* Restore coverage for svX code [`PR #799`_].
* Address deprecated np.int and np.float dependencies [`PR #797`_].
* Functionality to download and reformat files for Gaia DR3 [`PR #796`_].

.. _`PR #796`: https://github.com/desihub/desitarget/pull/796
.. _`PR #797`: https://github.com/desihub/desitarget/pull/797
.. _`PR #799`: https://github.com/desihub/desitarget/pull/799
.. _`PR #800`: https://github.com/desihub/desitarget/pull/800

2.5.0 (2022-04-22)
------------------

* Better functionality for fiber-based ToOs and overrides [`PR #795`_]:
    * Append new ToOs to the ledger rather than fully overwriting it.
    * Create a separate ToO-fiber file for ``TOO_TYPE==FIBER`` targets.
    * Don't allow high-priority fiber-override ToOs in the Main Survey.
        * Addresses `issue #794`_.
    * Create new mtl-done files to log when MTL overrides were forced.
    * When forcing MTL overrides, always process all ledgers:
        * This makes reproducibility easier to track for alt MTL ledgers.
* Added a notebook about running Main Survey targeting [`PR #791`_].
    * To accompany the DESI target selection pipeline paper.

.. _`PR #791`: https://github.com/desihub/desitarget/pull/791
.. _`issue #794`: https://github.com/desihub/desitarget/issues/794
.. _`PR #795`: https://github.com/desihub/desitarget/pull/795

2.4.0 (2022-01-20)
------------------

* A couple of MTL maintenance updates [`PR #789`_]. Includes:
    * Turn off BACKUP MTL processing for the Main Survey (for now).
    * Allow the file format for override ledgers to be forced.
        * Addresses `issue #784`_.
* Restore ``select_mock_targets`` to a working state [`PR #788`_].
* Add optional ``[grz]fiberflux`` arguments to the ``ELG``, ``LRG``, and
  ``BGS`` color-cut selection functions to support the `desisim`
  template-generating code (see `desisim/PR #556`_) [`PR #786`_].
* Extra functionality for splitting randoms by HEALPixel [`PR #785`_]:
    * Correctly process catalogs with an existing ``HPXPIXEL`` column.
* Functionality to split random catalogs by HEALPixel [`PR #783`_].
    * Allows the io/reading utilities to be used on the resulting files.
* More accurately round pixel coordinates for randoms [`PR #782`_].
    * Alters brick-based values for randoms (e.g. NOBS/MASKBITS/PSFSIZE).

.. _`PR #782`: https://github.com/desihub/desitarget/pull/782
.. _`PR #783`: https://github.com/desihub/desitarget/pull/783
.. _`PR #785`: https://github.com/desihub/desitarget/pull/785
.. _`desisim/PR #556`: https://github.com/desihub/desisim/pull/556
.. _`issue #784`: https://github.com/desihub/desitarget/issues/784
.. _`PR #786`: https://github.com/desihub/desitarget/pull/786
.. _`PR #788`: https://github.com/desihub/desitarget/pull/788
.. _`PR #789`: https://github.com/desihub/desitarget/pull/789

2.3.0 (2021-12-14)
------------------

* Fix ragged array warning in geomask.circle_boundaries() [`PR #781`_]:
    * Addresses `issue #779`_.
* Finalize MTL logic for reprocessed tiles [`PR #780`_]. Logic is:
    * Assemble all previous observations that touch a reprocessed tile.
        * Include any new, reprocessed observations.
        * Find the most recent for unique ``TILEID`` + ``TARGETID``.
        * Store these in a redshift catalog (an "all-zcat").
    * Determine the order in which tiles were originally processed.
    * Loop through the tiles in this original order.
        * Start with the ``UNOBS`` state.
        * Update the ``UNOBS`` state with entries in the "all-zcat".
        * Recover the final state for each ``TARGETID``.
        * Add the progression, WITH ``BAD`` observations, to the ledgers.
    * Also includes:
        * Mock-up (unique) ``TIMESTAMPs`` instead of delaying the code.
        * Deprecate ``numobsfromzcat`` as a user-specified option.
            * as we now always retrieve ``NUMOBS`` from the ledger.

.. _`issue #779`: https://github.com/desihub/desitarget/issues/779
.. _`PR #780`: https://github.com/desihub/desitarget/pull/780
.. _`PR #781`: https://github.com/desihub/desitarget/pull/781

2.2.1 (2021-11-22)
------------------

* Small modification on skyhealpixs.py [`PR #776`_]:
    * Adjust the per-healpix file name.
    * Set (nside, nest) arguments, defaulting to (64, True).

.. _`PR #776`: https://github.com/desihub/desitarget/pull/776

2.2.0 (2021-11-21)
------------------

* Add ``SCND_TARGET`` for backup targets if nosec is passed [`PR #775`_].
* Add another MWS backup object type BACKUP_GIANT_LOP. The default
  BACKUP_GIANT category is now downsampled with galactic latitude to
  avoid having large densities [`PR #772`_].
* Change backup target priorities to be between 15-30 to be able to place
  new object types in between [`PR #772`_].
* Use Gaia to look up good sky positions for stuck fibers [`PR #771`_].

.. _`PR #771`: https://github.com/desihub/desitarget/pull/771
.. _`PR #772`: https://github.com/desihub/desitarget/pull/772
.. _`PR #775`: https://github.com/desihub/desitarget/pull/775

2.1.0 (2021-11-16)
------------------

* First steps towards MTL for reprocessed tiles [`PR #774`_]. Includes:
    * Finding reprocessed tiles using ``ARCHIVEDATE`` and ``TIMESTAMP``.
    * Adding a ``--reprocess`` option to the run_mtl_loop script.
        * MTL will only reprocess when forced to do so.
    * Keep reprocessing completely separate from "standard" MTL looping.
        * So the approaches can be run independently.
    * Looser error checking because we may be reprocessing piecemeal.
        * i.e. zdone could change from true to false for some tiles.
    * The skeleton of the logic for updating reprocessed targets.
        * In the :func:`mtl.reprocess_ledger()` function.
        * This will need tested and updated in a future PR.

.. _`PR #774`: https://github.com/desihub/desitarget/pull/774

2.0.0 (2021-11-11)
------------------

* Add ``ARCHIVEDATE`` to the mtl done files and data model [`PR #773`_].
    * Also change the type of ``ZDATE`` to int64.
    * These changes will not generally be backward compatible for MTL.
* Fix some typos in variables' names in the targeting cuts [`PR #770`_].
  All of those likely never were triggered in production.
* Find MTL-processed tiles that don't overlap future tiles [`PR #768`_]:
    * Add code to purge such tiles from the MTL done files and ledgers.
    * Also improve reading headers and header values from .ecsv files.
    * Also update GAIA EDR3 files to include RA/Dec errors and REF_EPOCH.
* Update targetmask and cuts for backup program [`PR #766`_]:
    * Matches description in backup program document.
* Also use the ops/tiles-specstatus.ecsv tile file for SV [`PR #765`_].
* Fix a few variable name typos in the target selection code [`PR #770`_].
  All of those likely never were triggered in production.

.. _`PR #765`: https://github.com/desihub/desitarget/pull/765
.. _`PR #766`: https://github.com/desihub/desitarget/pull/766
.. _`PR #768`: https://github.com/desihub/desitarget/pull/768
.. _`PR #770`: https://github.com/desihub/desitarget/pull/770
.. _`PR #773`: https://github.com/desihub/desitarget/pull/773

1.3.0 (2021-09-20)
------------------

* Add secondaries to MTL ledgers without merging [`PR #764`_]:
    * Fix a bug reading ecsv headers with :func:`io.read_ecsv_header()`:
        * Now strictly extracts dictionaries after the meta keyword.
    * Add new targeting bits for ``RR_LYRAE`` and ``MWS_FAINT_*``.
    * Update :func:`secondary.select_secondary()` to ignore primaries:
        * Every target is effectively treated as an ``OVERRIDE`` target.
        * Adds a ``TARGETID`` based on ``main2`` to prevent duplicates.
    * Add a new ``add_secondary_no_merge`` script.
    * Functionality to append to ledgers in :func:`io.write_mtl()`.
    * Similarly, add an append option to ``make_initial_ledger`` script.
* Functionality to override MTL ledger entries [`PR #763`_]. Includes:
    * ``add_to_override_ledgers`` to create or expand override ledgers.
    * ``force_mtl_overrides`` to force overrides into the MTL ledgers.
    * Processing overrides automatically as part of the MTL loop.
    * Override ledgers can be read using MTL utilities in desitarget.io.
* Add a ``TIMESTAMP`` to the Main Survey ToO Ledgers [`PR #761`_].
* Add ``POORDATA`` bit 11 to zwarn_mask for consistency with redrock
  [`PR #757`_].

.. _`PR #757`: https://github.com/desihub/desitarget/pull/757
.. _`PR #761`: https://github.com/desihub/desitarget/pull/761
.. _`PR #763`: https://github.com/desihub/desitarget/pull/763
.. _`PR #764`: https://github.com/desihub/desitarget/pull/764

1.2.2 (2021-07-08)
------------------

* No code changes. We tagged 1.2.2 due to a glitch while tagging 1.2.1.
    * 1.2.1 exists on GitHub, but not for local developer updates.
    * Do NOT use 1.2.1 for any purpose.
    * ALWAYS use 1.2.2 instead.

1.2.1 (2021-07-08)
------------------

* Speed-ups and bug-fixes for I/O [`PR #753`_]. Includes:
    * Read all types of MTL ledgers, including SV3 and Main Survey 1.0.0.
        * Addresses `issue #749`_.
        * Also in `PR #755`_ as I needed it to make progress in that PR.
    * Implement faster version of :func:`io.read_targets_in_tiles()`.
        * Speed-ups are in new :func:`io.read_targets_in_tiles_quick()`.
    * Implement faster version of :func:`mtl.inflate_ledger()`.
        * Speed-ups are in new :func:`mtl.match_ledger_to_targets()`.

1.2.0 (2021-06-19)
------------------

* Update the data model for Main Survey MTL [`PR #755`_]. Includes:
    * Read all types of MTL ledgers, including SV3 and Main Survey 1.0.0.
        * Addresses `issue #749`_.
        * Also part of `PR #753`_ but I needed it to make progress.
    * Change the location of the "ZTILE" (zdone=True/False) file:
        * For sv it was $ZCAT_DIR/tiles.csv
        * For main it will be $MTL_DIR/../ops/tiles-specstatus.ecsv
    * A workaround to process SV3 files that have Main-like fibermaps.
* Add new ZWARN bits BAD_SPECQA and BAD_PETALQA [`PR #754`_].
* ``make_zqso_files`` more robust to individual tile,night,petal problems
  while still processing the others [`PR #752`_].
* Add final QSO decision logic to full Main Survey MTL loop [`PR #751`_].
* Make creation of zqso catalogs robust to missing columns [`PR #750`_].

.. _`issue #749`: https://github.com/desihub/desitarget/issues/749
.. _`PR #750`: https://github.com/desihub/desitarget/pull/750
.. _`PR #751`: https://github.com/desihub/desitarget/pull/751
.. _`PR #752`: https://github.com/desihub/desitarget/pull/752
.. _`PR #753`: https://github.com/desihub/desitarget/pull/753
.. _`PR #754`: https://github.com/desihub/desitarget/pull/754
.. _`PR #755`: https://github.com/desihub/desitarget/pull/755

1.1.1 (2021-05-29)
------------------

* Turn off the ``MWS_FAINT`` target classes [`PR #748`_]. Includes:
    * Don't set any of the ``MWS_FAINT`` target bits.
    * No need to exempt ``MWS_FAINT`` from forced ledger TIMESTAMPs.
    * Remove special logic for merging ``MWS_FAINT`` with secondaries.

.. _`PR #748`: https://github.com/desihub/desitarget/pull/748

1.1.0 (2021-05-29)
------------------

* Don't allow ``MWS_FAINT`` classes to affect secondaries [`PR #746`_].
* Set up the end-to-end MTL Main Survey loop [`PR #744`_]. Includes:
    * mtl-done-tiles file ``TIMESTAMP`` is later than any ledger entry.
    * Read the zcats from the zqso files instead of making a "backstop".
    * Add ``IS_QSO_QN`` column to the initial ledgers.
        Again, this is not backwards-compatible to version `1.0.0`.
* override_subpriority support duplicate input TARGETID from secondaries
  [`PR #743`_].
* Support reading mtl 1.0.0 format with different columns [`PR #742`_].
* Enable optional subpriority overrides [`PR #740`_, `PR #741`_].
* Allow initial ledgers to use a preordained timestamp [`PR #739`_].
    * ``MWS_FAINT`` targets can be exempted from this timestamp.
    * Also change data model for initial ledgers:
        * ``ZS`` and ``ZINFO`` are replaced by ``Z_QN``
	* This is not backwards-compatible to version `1.0.0`
    * Fix `PR #734`_ bug where ``hpxlist`` was used in `write_secondary`.
* Ensure fixed order of input files for reproducible outputs [`PR #738`_].
* Refactor data model and I/O for the QSO zcats [`PR #737`_]. Includes:
    * New directory structures.
    * Allow filenames to be passed instead of TILE/NIGHT combinations.
    * Always run QuasarNP (QN) by default.
    * Update which redrock columns are populated in the output files.
    * Only include output columns for afterburners that are run.
* Add option to use Gaia EDR3 when selecting GFAs [`PR #734`_]. Also:
    * Initialize ``SUBPRIORITY`` with better random seeds.
         * This is crucial when parallelizing across HEALPixels.
    * Document that the ``io.write_`` routines alter ``SUBPRIORITY``.
         * Plus, add a keyword to turn that overwriting behavior off.
    * Add ``leq`` kwarg when reading ledgers with a specific `isodate`.
         * Allows ledger entries to be read BEFORE or ON that date.
         * Supplements the default of reading STRICTLY BEFORE that date.
* Fix bug leading to zero MWS_FAINT targets [`PR #733`_].

.. _`PR #733`: https://github.com/desihub/desitarget/pull/733
.. _`PR #734`: https://github.com/desihub/desitarget/pull/734
.. _`PR #737`: https://github.com/desihub/desitarget/pull/737
.. _`PR #738`: https://github.com/desihub/desitarget/pull/738
.. _`PR #739`: https://github.com/desihub/desitarget/pull/739
.. _`PR #740`: https://github.com/desihub/desitarget/pull/740
.. _`PR #741`: https://github.com/desihub/desitarget/pull/741
.. _`PR #742`: https://github.com/desihub/desitarget/pull/742
.. _`PR #743`: https://github.com/desihub/desitarget/pull/743
.. _`PR #744`: https://github.com/desihub/desitarget/pull/744
.. _`PR #746`: https://github.com/desihub/desitarget/pull/746

1.0.1 (2021-05-14)
------------------

* Add $SKYBRICKS_DIR to module config [`PR #732`_].
    * Also, make more portable by using $DESI_ROOT.

.. _`PR #732`: https://github.com/desihub/desitarget/pull/732

1.0.0 (2021-05-12)
------------------

* Near-final Main Survey MTL logic for repeats [`PR #731`_]. Includes:
    * All MWS targets are observed twice before dropping to DONE.
        * The repeat is at an interstitial, relatively low priority.
        * Except MWS_BHB, which is repeated at relatively high priority.
    * All QSO targets are observed twice before dropping to DONE.
        * The repeat is at an interstitial, relatively low priority.
        * Except z > 1.6 quasars, which receive 4 observations:
            * QSOs at z > 2.1 are repeated at high priority.
            * QSOs at 1.6 < z < 2.1 repeated at relatively low priority.
        * Same logic is applied for secondaries that have flavor QSO.
    * All other primaries are observed once before dropping to DONE.
    * Expand ``TARGET_STATE`` to include full bit-names for all targets.
        * Previously, BGS, MWS, secondary only had "BGS", "MWS", "SCND".
    * Add some extra informational redshift columns in the ledgers:
        * ``ZS`` intended to hold RR for redrock, QN for QuasarNET, etc.
        * ``ZINFO`` intended as a catch-all for algorithmic updates.
    * Also fix a bug when substituting Gaia EDR3 values into the sweeps.
        * ``REF_EPOCH`` wasn't being written.
* Update desitarget.skybricks to support skybricks/v3 [`PR #730`_].
    * The v3 format uses fits.fz files instead of .fits.gz.

.. _`PR #730`: https://github.com/desihub/desitarget/pull/730
.. _`PR #731`: https://github.com/desihub/desitarget/pull/731

0.58.0 (2021-05-09)
-------------------

* Update Main Survey bit-mask information [`PR #729`_]. Includes:
    * Add new secondary targets (Globular Clusters and Dwarfs).
    * Update priorities and numobs for each bit.
    * Debug code that sets which secondaries can override MWS targets.
* Update `PR #723`_ to fix a transcription bug [`PR #728`_].
* Clean up the QSO code for the Main Survey [`PR #727`_]. Includes:
    * Remove QSO selection code for data releases prior to DR9.
    * Remove code that selects high-redshift quasars (``QSO_HIZ``).
    * Also, change the initial priorities for some of the ELG classes:
        * ``ELG_VLO`` is now 3000, ``ELG_LOP`` is now 3100.
* Update the ELG/LRG code for the Main Survey [`PR #726`_]. Includes:
    * Deprecate the ``LRG_LOWDENS`` targeting bit. It was never used.
    * Upweight 10% of the "filler" ELG sample to the LRG priority.
* New BGS faint limits to obtain a target density of ~1400 [`PR #725`_].
    * new limits are r< 20.175 for DECaLS and r<20.22 for BASS/MzLS.
* Add utility functions ``decode/encode_negative_targetid(ra,dec,group)``
  unique to at least 2 milliarcsec [`PR #724`_].
* Update baseline LRG selection [`PR #723`_]. Changes from SV3 include:
    * Change the zfiber faint limit from 21.7 to 21.6.
    * Change the low-z limit from z>0.3 to z>0.4.
    * Change the overall density from 800/sq.deg. to 600/sq.deg.
    * Remove the LRG_LOWDENS target bit.
* Add ``desispec.skybricks`` to lookup ra,dec sky locations [`PR #722`_].
* Update MWS cuts to Gaia EDR3 [`PR #720`_]. Includes:
   * AEN stellarity cut now 2 (previously 3).
   * Parallax floor now 0.3 mas (previously 1 mas).
   * RED/BROAD proper motion split now a function of magnitude.
   * ASTROMETRIC_PARAMS_SOLVED checks account for value in EDR3.
* Add `MWS-FAINT-RED`, `MWS-FAINT-BLUE` Main Survey classes [`PR #719`_].
* Prepare the Main Survey cuts and bit-masks [`PR #718`_]. Includes:
   * Transfer the SV3 cuts and extra SV3 bits into the Main Survey files.
   * Include the full slate of secondary target bits for the Main Survey.
   * Add formalism to up the priority of some ELGs to the LRG priority.
   * Include a new "filler" ELG class (``ELG_VLO``).
   * Remove any individual references to a ``GRAY`` program for bits.
   * Increase the default density of sky fibers by a factor of 4.
   * Add a kwarg to restore the initial ledger state when reading MTLs.
   * Speed up the unit test for selecting targets in caps/boxes/pixels.
   * Fix a bug where WD standards weren't being selected in BACKUP tiles.
* Update LyA QSO zcats with MgII absorption redshifts [`PR #717`_].
* Explicitly permit secondary bits that can drive updates to MWS primary
  targets by adding an updatemws flag to targetmask entries [`PR #716`_].
* Add EDR3 options to code that writes Gaia-matched sweeps [`PR #715`_].
   * Also add ``gaiasub`` option when selecting targets, which is used
     to swap EDR3 proper motions/parallaxes for values in sweeps files.
* New function and bin script to make QSO redshift catalogs [`PR #714`_].
   * Incorporates functionality from QuasarNET and SQUEzE.

.. _`PR #714`: https://github.com/desihub/desitarget/pull/714
.. _`PR #715`: https://github.com/desihub/desitarget/pull/715
.. _`PR #716`: https://github.com/desihub/desitarget/pull/716
.. _`PR #717`: https://github.com/desihub/desitarget/pull/717
.. _`PR #718`: https://github.com/desihub/desitarget/pull/718
.. _`PR #719`: https://github.com/desihub/desitarget/pull/719
.. _`PR #720`: https://github.com/desihub/desitarget/pull/720
.. _`PR #722`: https://github.com/desihub/desitarget/pull/722
.. _`PR #723`: https://github.com/desihub/desitarget/pull/723
.. _`PR #724`: https://github.com/desihub/desitarget/pull/724
.. _`PR #725`: https://github.com/desihub/desitarget/pull/725
.. _`PR #726`: https://github.com/desihub/desitarget/pull/726
.. _`PR #727`: https://github.com/desihub/desitarget/pull/727
.. _`PR #728`: https://github.com/desihub/desitarget/pull/728
.. _`PR #729`: https://github.com/desihub/desitarget/pull/729

0.57.2 (2021-04-18)
-------------------

* Update data model of MTL ledgers for the Main Survey [`PR #712`_]:
   * Express the ``TIMESTAMP`` in strict ISO format.
   * Ensure ``TARGET_STATE`` is a long enough string for all states.
   * Allow new columns to be easily added to the zcat/MTL ledgers.
       * In preparation for SQUEzE, QuasarNET, etc.
   * Don't assume first 500 fibermap rows are unique targets for a petal.
   * Simplify the data model for ToO ledgers and default to .ecsv format.
       * In preparation for committing ToO ledgers to svn.
* Fix new ``ZWARN`` unit test from `PR #710`_ [`PR #711`_].
* General improvements to MTL functionality [`PR #710`_]. Includes:
   * Significant speed-up of :func:`mtl.inflate_ledger()`.
   * Unit test to compare the desitarget ``ZWARN`` bit-mask to redrock.

.. _`PR #710`: https://github.com/desihub/desitarget/pull/710
.. _`PR #711`: https://github.com/desihub/desitarget/pull/711
.. _`PR #712`: https://github.com/desihub/desitarget/pull/712

0.57.1 (2021-04-07)
-------------------

* Late-breaking updates to MTL for SV3 [`PR #709`_]:
    * Never run the secondary ledgers for ``BACKUP`` targets.
        * Because they *have no* secondary ledgers.
    * Force anything with ``NUMOBS_INIT`` = 9 to ``NUMOBS_INIT`` = 3.
        * As we made a late decision to have 3 passes rather than 9.
        * The first ledger row will reflect 9 to match the target files.
	    * Subsequent rows will change to ``NUMOBS_INIT`` = 3.
	    * And ``NUMOBS_MORE`` will appropriately drop to 2.
* When making a zcat, update ``ZWARN`` using ``DELTACHI2`` [`PR #707`_]:
    * Flag ``ZWARN`` for all targets with ``DELTACHI2 < 25``.
    * Also flag ``BGS`` targets in bright-time with ``DELTACHI2 < 40``.

.. _`PR #707`: https://github.com/desihub/desitarget/pull/707
.. _`PR #709`: https://github.com/desihub/desitarget/pull/709

0.57.0 (2021-04-04)
-------------------

* Updates to MTL schema for SV3 [`PR #706`_]. Includes:
    * Add priorities and initial numbers of observations for SV3.
    * Ensure targets that are both of ELG/QSO revert to QSO if z > 1.6.
    * Turn off the "unlimited BGS observations" Main Survey code for SV3.
    * Add the ``ZWARN`` bitmask to the desitarget bitmask yaml file.
    * Fix a bug where SV2 secondaries didn't have a ``flavor`` property.
        * ``flavor`` in this context is, e.g., ``SPARE``, ``DEDICATED``.
        * Just caught this now as we didn't have secondaries for SV2.
    * Don't process observations if ``ZWARN`` includes ``NODATA``.
        * Such observations are now completely ignored in the MTL loop.
    * Create a system to decrement priorities for ``MORE_ZWARN`` sources.
        * The decrement amount can be controlled by a bit-property.
        * This property is called ``ZWARN_DECREMENT``.
* Updates to BGS for SV3 [`PR #705`_].
    * Updating the BGS bright limit to r > 12 & rfibertotmag > 15.
    * Slightly different faint limits for BASS/MzLS and DECaLS.
        * For both r and rfibermag.
* Bright limit (GAIA_G > 15) AND (ZFIBERTOT > 15) for MWS [`PR #704`_].
    * Applied to all MWS targets (``BROAD/NEARBY/WD/BHB``).
* Further updates to the LRG selection for SV3 [`PR #703`_]. Includes:
    * Change bright-end cut to ``zfibertot`` > 17.5 (instead of > 16).
    * Add low-density (600-per-sq.-deg.) LRG sample (``LRG_LOWDENS``).
        * Bit is informational as ``LRG_LOWDENS`` is a subset of ``LRG``.
    * Update the intersphinx URLs to fix the online documentation builds.

.. _`PR #703`: https://github.com/desihub/desitarget/pull/703
.. _`PR #704`: https://github.com/desihub/desitarget/pull/704
.. _`PR #705`: https://github.com/desihub/desitarget/pull/705
.. _`PR #706`: https://github.com/desihub/desitarget/pull/706

0.56.0 (2021-03-31)
-------------------

* Update the MTL loop to work for secondary ledgers for sv3 [`PR #702`_]:
    * Add tile file to check secondary processing tracks with primaries.
        * called ``scnd-mtl-done-tiles.ecsv``.
    * Default to running secondary ledgers whenever primaries are run.
        * i.e. specifically in the ``run_mtl_loop`` script.
    * Catch some special cases for secondaries.
        * e.g. secondary QSOs should update like primary QSOs.
    * Set ``NUMOBS`` to more sensible numbers for secondary targets.
        * let ``NUMOBS_MORE`` drop to zero and ``PRIORITY`` to ``DONE``.
* Revert ``ELG_LOP`` back to being its own target class [`PR #701`_].
    * But maintain the correct behavior for ``ELG_HIP`` when making MTLs.
* Some bug fixes for SV3 [`PR #700`_]. Includes:
    * Turn on the ``BGS_WISE`` bit, which had been deprecated.
    * Correct behavior for ``ELG_HIP`` when making MTLs.
        * Also change ``ELG_LOP`` to just ``ELG`` for simplicity.
* Update the LRG selection for SV3 (The 1% Survey) [`PR #699`_]:
    * Replace zfiber>16 with zfibertot>16 to reject bright star shreds.

.. _`PR #699`: https://github.com/desihub/desitarget/pull/699
.. _`PR #700`: https://github.com/desihub/desitarget/pull/700
.. _`PR #701`: https://github.com/desihub/desitarget/pull/701
.. _`PR #702`: https://github.com/desihub/desitarget/pull/702

0.55.0 (2021-03-29)
-------------------

* Another update to the data model for the MTL loop [`PR #698`_].
* Update the secondary target bits for SV3 [`PR #697`_].
    * Also make ``FIBERTOTFLUX_*`` available for target cuts.
* Update the ELG selection for SV3 [`PR #696`_]:
    * Add functionality for low (LOP) and high (HIP) priority ELGs.
* Update the BGS selection for SV3 [`PR #695`_]. Main changes include:
    * ``BGS_FAINT`` goes as deep as r-tot mag of 20.3.
    * ``BGS_FAINT`` also includes a fibermag-color based selection.
    * ``BGS_BRIGHT`` maintains the same r-tot mag limits (< 19.5).
    * Revive the ``BGS_WISE`` bit/``TARGTYPE`` to select AGN (~3 /deg^2).
    * Increase the r-tot mag faint limit by ~0.025 mags for BASS/MzLS.
        * Now goes to r-tot < 19.5+0.025 for ``BGS_BRIGHT`` sample
	  and to 19.5+0.025 < r-tot < 20.3+0.025 for ``BGS_FAINT``.
    * Promote 20% of ``BGS_FAINT`` to ``BGS_FAINT_HIP`` (instead of 10%).
* Update the LRG selection for SV3 (The 1% Survey) [`PR #694`_]:
    * Add fainter (and higher redshift) LRG targets.

.. _`PR #694`: https://github.com/desihub/desitarget/pull/694
.. _`PR #695`: https://github.com/desihub/desitarget/pull/695
.. _`PR #696`: https://github.com/desihub/desitarget/pull/696
.. _`PR #697`: https://github.com/desihub/desitarget/pull/697
.. _`PR #698`: https://github.com/desihub/desitarget/pull/698

0.54.0 (2021-03-26)
-------------------

* Update MTL loop for new data model [`PR #693`_]. Includes:
    * Functionality to make initial ledgers for secondary targets.
    * Use the ``ZTILE`` file to look-up redshift "done-ness" (``zdone``)
        * instead of relying on a "done" directory.
    * Also derive the survey and program/obscon from the ``ZTILE`` file.
    * Switch to reading the ``zbest`` files in the cumulative directory.
    * Remove -ve ``TARGETIDs`` before matching.
    * Add the date that redshifts were extracted to the mtl tiles file.
    * Add the root redshift directory (``ZCAT_DIR``) to the manifest.
* Change minimum r_value for QSO RF from 17.5 to 16.5 [`PR #692`_].
* Some clean-up for the 1% Survey [`PR #691`_]. Includes:
    * Don't allow ``BGS_FAINT`` targets to be observed in ``DARK``.
    * Warn about primary targets that might be too bright.
    * Have a single function for calculating UTC time stamps.
    * Functionality to read ledgers strictly before a certain UTC time.
    * Centralize and speed up routines to match arrays on ``TARGETID``.
* Update ToO Ledger with TOOID and HI/LO priority options [`PR #690`_].
* Add an ``sv3_cuts.py`` module and sv3 bitmask yaml file [`PR #689`_].
* Don't pass the DR when constructing MTL filenames [`PR #688`_].
* Don't insist that ``ZTILEID`` has to be in the ``zcat`` [`PR #687`_].
* Install the SV2-related data files [`PR #686`_].

.. _`PR #686`: https://github.com/desihub/desitarget/pull/686
.. _`PR #687`: https://github.com/desihub/desitarget/pull/687
.. _`PR #688`: https://github.com/desihub/desitarget/pull/688
.. _`PR #689`: https://github.com/desihub/desitarget/pull/689
.. _`PR #690`: https://github.com/desihub/desitarget/pull/690
.. _`PR #691`: https://github.com/desihub/desitarget/pull/691
.. _`PR #692`: https://github.com/desihub/desitarget/pull/692
.. _`PR #693`: https://github.com/desihub/desitarget/pull/693

0.53.0 (2021-03-18)
-------------------

* Update the ELG selection for SV2 [`PR #685`_].
* Implement full MTL loop [`PR #684`_]. Includes:
    * Modify ledgers based on any new tiles in a ``zcat`` directory.
    * An MTL tile file to track which tiles have been processed by MTL.
    * Read standard tile file to get observing conditions for each tile.
        * Only update ledgers for tiles with the appropriate conditions.
    * Option to use the ledgers themselves to updated ``NUMOBS``
        * instead of expecting ``NUMOBS`` to be in the ``zcat``.
    * A command-line script to execute the full loop.
        * Input directories and files can be environment variables.
    * The ``zcat`` now requires a ``ZTILEID``
        * indicating which tile was used to update the redshifts.
* Update the LRG selection for SV2 [`PR #683`_]:
    * Switch from optical to IR as the (tentative) baseline selection.
    * Tweak the low-z and and IR sliding cuts.
    * Remove bright (G<18) GAIA sources.

.. _`PR #683`: https://github.com/desihub/desitarget/pull/683
.. _`PR #684`: https://github.com/desihub/desitarget/pull/684
.. _`PR #685`: https://github.com/desihub/desitarget/pull/685

0.52.0 (2021-03-13)
-------------------

* New secondary bits for COSMOS/unusual point sources [`PR #682`_].
* Add formalism to make ledger for BACKUP targets [`PR #681`_].
* New QSO target selection in SV2 [`PR #680`_] for validation:
    * RF file (dr9_final) trained with significance > 10 and SV QSOs.
    * push selection to r < 23.
    * add W1/W2 cut (< 22.3).
    * update notebook with example.
* Prepare SV2 for the ".1% Survey" [`PR #679`_]. Includes:
    * Add an ``sv2_cuts.py`` module and an sv2 bitmask yaml file.
    * Rename ``POOR`` observing conditions to be ``BACKUP`` throughout.
    * Retain ``BACKUP`` targets that are duplicates. Specifically:
        * duplicates between Gaia-only and Legacy Surveys targets.
        * these are the same source with different ``TARGETID``
	    * (one derived from Gaia and one from the Legacy Surveys).
        * these can be removed using ``REF_ID`` (Gaia ``SOURCE_ID``).

.. _`PR #679`: https://github.com/desihub/desitarget/pull/679
.. _`PR #680`: https://github.com/desihub/desitarget/pull/680
.. _`PR #681`: https://github.com/desihub/desitarget/pull/681
.. _`PR #682`: https://github.com/desihub/desitarget/pull/682

0.51.0 (2021-03-07)
-------------------

* Finalize dedicated secondaries for sv1->sv2 transition [`PR #678`_].
    * Deprecates Targets of Opportunity as standard secondary targets.
    * ToOs will be handled by a separate ledger-based mechanism.
* Main Survey, secondary, outside-footprint target updates [`PR #677`_]:
    * Update priorities for some secondary programs.
    * MTL changes to reobserve 0.7 < z < 2.1 QSOs at low priority.
        * Requested by two secondary programs.
    * Allow secondaries to be truncated to first N targets in a file.
    * Add fluxes/mags to the file of "standalone" secondaries.
    * Apply bright star mask and a mag > 16 limit to secondary targets.
    * Mask Main Survey MWS targets on BRIGHT and GALAXY using MASKBITS.
    * Debug reading MTL ledger headers, now that they have units.
    * Apply non-linear correction to de-extinct Gaia magnitudes TWICE.
    * Add ``PHOT_G_N_OBS`` to the Gaia edr3 data model.
* Add formalism for Targets of Opportunity [`PR #676`_]. Includes:
    * New ToO module.
    * Function and script to write an initial ToO .ecsv ledger.
    * Function and script to convert the ledger to a targets file.
        * Includes checks on the ledger format and fiber allocations.
* Migrated unit tests to GitHub Actions [`PR #675`_].

.. _`PR #675`: https://github.com/desihub/desitarget/pull/675
.. _`PR #676`: https://github.com/desihub/desitarget/pull/676
.. _`PR #677`: https://github.com/desihub/desitarget/pull/677
.. _`PR #678`: https://github.com/desihub/desitarget/pull/678

0.50.0 (2021-01-29)
-------------------

* Improved functionality for Gaia-only targets [`PR #673`_]. Includes:
    * Deredden Gaia colors when selecting Gaia-only standards.
        * Add a general function to de-extinct Gaia magnitudes.
        * Add E(B-V) to supplemental targets for downstream calibrations.
    * Add a ``flavor`` property to the secondary targets.
        * Flavor can be "SPARE", "DEDICATED", "SSV", "QSO", "TOO".
        * Add unit test to check allowed values of flavor.
    * Update priorities for dedicated secondary targets.
        * Now they can be distinguished from spare targets by ``flavor``.
    * Include ``PHOTSYS`` of "G" for Gaia-only targets.
    * Fix minor bugs that arose due to recent changes in the data model.
    * Add code to scrape Gaia EDR3 flat (csv) files from the web.
        * And reformat them as FITS files, and by HEALPixel.
* Updates to MWS main survey target cuts [`PR #672`_]. Includes:
    * Add bright limit to MWS_NEARBY
    * Add MWS_BHB as main survey class

.. _`PR #672`: https://github.com/desihub/desitarget/pull/672
.. _`PR #673`: https://github.com/desihub/desitarget/pull/673

0.49.0 (2021-01-18)
-------------------

* General clean-up for final DR9 imaging [`PR #670`_]. Includes:
    * Debug primary-secondary cross-matching:
        * remove duplicate secondaries that match two primaries...
        * ...NOT duplicate primaries that match two secondaries.
    * Catch if no Gaia sources are found when making Gaia-only standards.
    * Shift Gaia-based morphological cuts to a single function.
    * Add or update wiki versions referenced in doc strings.
    * Change cuts for bright, Main Survey standards to G > 16.
    * Debug and streamline "outside-of-the-footprint" randoms.
    * Read the actual RELEASE number for randoms from file headers.
        * Rather than assuming a single, canonical North/South RELEASE.
    * Add new WD_BINARIES secondary program that is split by DARK/BRIGHT.

.. _`PR #670`: https://github.com/desihub/desitarget/pull/670

0.48.0 (2021-01-09)
-------------------

* First run of secondaries with real target files [`PR #669`_]. Includes:
    * Add Gaia-only standard stars to the MWS masks for SV, Main Survey:
        * `GAIA_STD_FAINT`, `GAIA_STD_BRIGHT`, `GAIA_STD_WD`.
    * General optimization, updating and debugging of the secondary code.
    * Get `TARGETIDs` from the input sweeps, not just the actual targets.
    * Add the first full bitmask for the SV1 secondary target files.
    * Updates to the data model to better reflect the primary targets.
* Clean-up minor style and doc issues from `PR #636`_ [`PR #668`_].
* Updates and bug fixes for DR9 now SV is on-sky [`PR #665`_]. Includes:
    * Pass `MASKBITS` column forward for GFAs.
    * Bug fixes necessitated by target files having a second extension.
        * Notably, not all shasums were checked in North/South overlaps.
    * Some minor additional functionality for creating randoms.
    * Clean-up code style and syntax errors introduced in `PR #664`_.
* Tutorial (and initial code) to train DR9 Random Forests [`PR #664`_].
* Simplify stellar SV bits [`PR #636`_]:
    * Secondary bit requirement for main stellar SV program to 4 bits.
    * Primary bright science WDs use the old algorithmic selection.

.. _`PR #636`: https://github.com/desihub/desitarget/pull/636
.. _`PR #664`: https://github.com/desihub/desitarget/pull/664
.. _`PR #665`: https://github.com/desihub/desitarget/pull/665
.. _`PR #668`: https://github.com/desihub/desitarget/pull/668
.. _`PR #669`: https://github.com/desihub/desitarget/pull/669

0.47.0 (2020-12-10)
-------------------

* Update the gr_blue ELG cut for DR9 imaging for SV [`PR #663`_]:

.. _`PR #663`: https://github.com/desihub/desitarget/pull/663

0.46.0 (2020-12-10)
-------------------

* Update ELG cuts for DR9 imaging for SV and Main Survey [`PR #662`_].
* Retune LRG cuts for DR9 and update the LRG SV target bits [`PR #661`_]:
    * Only use the default `BRIGHT`, `GALAXY` and `CLUSTER` masks.
        * i.e. ignore `ALLMASK` and `MEDIUM`.
    * Increase the SV faint limits from z < 20.5 to z < 21.0.
    * Increase the SV faint limits from zfiber < 21.9 to zfiber < 22.0.
* `PR #660`_: Work completed in `PR #661`_.
* Two main changes for BGS SV selection for DR9 [`PR #659`_]:
    * Remove FRACS* cuts, except for LOWQ superset.
    * Limit FIBMAG superset to r < 20.5 instead of r < 21.0.
* General clean-ups and speed-ups for DR9 work [`PR #658`_]. Includes:
    * Corrected data model when repartitioning skies into HEALPixels.
    * Faster versions of all of the `read_targets_in_X` functions:
        * e.g., `in_box`, `in_cap`, `in_tiles`, `in_hp`.
        * less general, but run faster by assuming the data model.
        * Speed-up is 10x or more for files pixelized at higher nsides.
    * Read "standard" `MASKBITS` cuts automatically for pixweight files.
    * Catch if MTL ledgers are at a lower resolution that target files.
* Extension of mag limit to 22.3 for RF selection [`PR #655`_].
* Add input sweep files and their checksums to target files [`PR #641`_].
    * Addresses `issue #20`_.

.. _`issue #20`: https://github.com/desihub/desitarget/issues/20
.. _`PR #641`: https://github.com/desihub/desitarget/pull/641
.. _`PR #655`: https://github.com/desihub/desitarget/pull/655
.. _`PR #658`: https://github.com/desihub/desitarget/pull/658
.. _`PR #659`: https://github.com/desihub/desitarget/pull/659
.. _`PR #660`: https://github.com/desihub/desitarget/pull/660
.. _`PR #661`: https://github.com/desihub/desitarget/pull/661
.. _`PR #662`: https://github.com/desihub/desitarget/pull/662

0.45.1 (2020-11-22)
-------------------

* Add RA/Dec to the Main Survey calls for the QSO RF in cmx [`PR #654`_].

.. _`PR #654`: https://github.com/desihub/desitarget/pull/654

0.45.0 (2020-11-22)
-------------------

* Clean-up for DR9-based commissioning [`PR #653`_]. Includes:
    * Use HEALPixels instead of ``BRICKIDs`` for supp_skies.
        * This avoids duplicated ``TARGETIDs`` where bricks span pixels.
        * Addresses `issue #647`_.
    * G < 19 for ``STD_DITHER_GAIA`` cmx targets near the Galaxy.
    * Allow ``gather_targets`` to restrict to a subset of columns.
    * Ignore new "light-curve" and "extra" flavors when finding sweeps.
    * Smarter processing of randoms when writing "bundled" slurm file.
        * Split pixelized files into N smaller files first...
        * ...then combine across pixels to make N random catalogs.
        * Never requires memory to write a very large random catalog.
* Tune the RF selection for QSOs in SV using DR9 imaging [`PR #652`_].
* Add RF files and threshold for each DR9 sub-footprint [`PR #648`_].

.. _`issue #647`: https://github.com/desihub/desitarget/issues/647
.. _`PR #648`: https://github.com/desihub/desitarget/pull/648
.. _`PR #652`: https://github.com/desihub/desitarget/pull/652
.. _`PR #653`: https://github.com/desihub/desitarget/pull/653

0.44.0 (2020-11-12)
-------------------

* Clean-up targets and randoms for the internal DR9 release [`PR #649`_]:
    * Add function :func:`geomask.imaging_mask()`:
        * Allows easier parsing of maskbits by string ("BRIGHT", etc.)
        * Establishes a default set of cuts on maskbits.
    * New executable ``alt_split_randoms`` (slower but saves memory).
    * Flexibility when adding MTL columns to randoms, to save memory:
        * MTL columns can still be added when running the randoms.
	* Or, can now be added when splitting a larger random catalog.
* Add notebook demonstrating ledgers [`PR #642`_].

.. _`PR #642`: https://github.com/desihub/desitarget/pull/642
.. _`PR #649`: https://github.com/desihub/desitarget/pull/649

0.43.0 (2020-10-27)
-------------------

* Add the ``STD_DITHER_GAIA`` target class for CMX [`PR #644`_].
    * For dither tests outside the Legacy Surveys footprint.
* Tune shifts between southern and northern imaging for DR9 [`PR #643`_].
* Update Travis for Py3.8/Astropy 4.x (fixes `issue #639`_) [`PR #640`_].
    * Also adds a useful script for recovering the QSO RF probabilities.
* Add units to all output files (addresses `issue #356`_) [`PR #638`_]:
    * Units for all output quantities are stored in `data/units.yaml`.
    * Unit tests check that output quantities have associated units.
    * Unit tests also check that all units are valid astropy units.
    * Also some more minor cleanup and speedups.

.. _`issue #356`: https://github.com/desihub/desitarget/issues/356
.. _`issue #639`: https://github.com/desihub/desitarget/issues/639
.. _`PR #638`: https://github.com/desihub/desitarget/pull/638
.. _`PR #640`: https://github.com/desihub/desitarget/pull/640
.. _`PR #643`: https://github.com/desihub/desitarget/pull/643
.. _`PR #644`: https://github.com/desihub/desitarget/pull/644

0.42.0 (2020-08-17)
-------------------

* Update the data model to address `issue #633`_ [`PR #637`_].
* Major refactor to MTL to implement ledgers [`PR #635`_]. Includes:
    * Code to make initial HEALPix-split ledger files from target files.
        * Ledgers can be produced for each observing layer.
        * Also includes an easy-to-use binary executable script.
        * New data model with timestamp, code version and target states.
    * Code to rapidly update MTL information by appending to a ledger.
        * Uses targets and a zcat with the current standard columns.
    * Functionality that works with either FITS or ECSV files.
    * Automatic trimming of target columns in :func:`mtl.make_mtl()`.
        * Saves memory, which may help with processing of mocks.
    * :func:`mtl.inflate_ledger()` to re-obtain trimmed target columns.
    * Code to write MTL files in a standard format.
    * Utility functions to read (FITS or ECSV) MTL ledgers:
        * In a set of HEALPixels (:func:`io.read_mtl_in_hp`)
        * In a set of tiles (:func:`read_targets_in_tiles` with mtl=True)
        * In a box (:func:`read_targets_in_box` with mtl=True)
        * In a cap (:func:`read_targets_in_cap` with mtl=True)
    * Can read entire ledger, or most recent entry for each ``TARGETID``.

.. _`issue #633`: https://github.com/desihub/desitarget/issues/633
.. _`PR #635`: https://github.com/desihub/desitarget/pull/635
.. _`PR #637`: https://github.com/desihub/desitarget/pull/637

0.41.0 (2020-08-04)
-------------------

* Support for python/3.8 and numpy/1.18, including new tests
  [`PR #631`_, `PR #634`_]
* Minor data model fixes, error checks and streamlining [`PR #627`_].
    * The most important change is that MWS science targets are no
      longer observed in GRAY or DARK, except for MWS_WDs.
* Cleanup: Avoid absolute path in resource_filename [`PR #626`_].
* Update masking to be "all-sky" using Gaia/Tycho/URAT [`PR #625`_]:
    * General desitarget functionality to work with Tycho files.
    * Deprecate using the sweeps to mask bright objects as this is now
      being done using MASKBITS from the imaging catalogs.
    * Functionality to allow masks to be built at different epochs, via
      careful treatment of Tycho/Gaia/URAT proper motions.
    * Bright star masks are now explicitly written to a $MASK_DIR.
    * The radius-magnitude relationship is now a single function.
    * Refactoring of unit tests to be simpler and have more coverage.
    * Skies and supplemental skies are now always masked by default.
    * A lack of backward compatibility, which should be OK as the masking
      formalism wasn't being extensively used.
* Functionality for iterations of SV beyond sv1 [`PR #624`_]. Includes:
    * A script to create the necessary files for new iterations of SV.
    * Generalized mask/cuts handling for survey=svX, X being any integer.
    * :func:`targets.main_cmx_or_sv` also updated to handle survey=svX.
    * Alter the automated creation of output SV target directory names:
        * write svX targets to /targets/svX/ instead of just targets/sv/.
    * Make TARGETID for secondary targets unique for iterations of SVX:
        * Schema is RELEASE=(X-1)*100 + SCND_BIT for SVX-like surveys...
	* ...and RELEASE=5*100 + SCND_BIT for the Main Survey.
* Adjust MWS SV1 target classes for new SV schedule [`PR #623`_]:
    * More generic names for clusters, stream, dwarf targets.
    * Remove ORPHAN, add CV.
    * Lower priority for SEGUE targets.

.. _`PR #623`: https://github.com/desihub/desitarget/pull/623
.. _`PR #624`: https://github.com/desihub/desitarget/pull/624
.. _`PR #625`: https://github.com/desihub/desitarget/pull/625
.. _`PR #626`: https://github.com/desihub/desitarget/pull/626
.. _`PR #627`: https://github.com/desihub/desitarget/pull/627
.. _`PR #631`: https://github.com/desihub/desitarget/pull/631
.. _`PR #634`: https://github.com/desihub/desitarget/pull/634

0.40.0 (2020-05-26)
-------------------

* Add RELEASE for dr9i, dr9j (etc.) of the Legacy Surveys [`PR #622`_].
* Repartition sky files so skies lie in HEALPix boundaries [`PR #621`_]:
    * Previously, unlike other target classes, skies were written such
      that the *brick centers* in which they were processed, rather
      than the sky locations themselves, lay within given HEALPixels.
    * :func:`is_sky_dir_official` now checks skies are partitioned right.
    * `bin/repartition_skies` now reassigns skies to correct HEALPixels.
    * In addition, also includes:
        * Significant (5-10x) speed-ups in :func:`read_targets_in_hp`.
        * Remove supplemental skies that are near existing sky locations.
          (which addresses `issue #534`_).
        * A handful of more minor fixes and speed-ups.
* Various updates to targeting bits and MTL [`PR #619`_]. Includes:
    * Don't select any BGS_WISE targets in the Main Survey.
    * Always set BGS targets with a ZWARN > 0 to a priority of DONE.
    * Add an informational bit for QSOs selected with the high-z RF
      (addresses `issue #349`_).
    * MWS targets should drop to a priority of DONE after one observation
      (but will always be higher priority than BGS for that observation).
    * Update the default priorities for reobserving Lyman-alpha QSOs
      (as described in `issue #486`_, which this addresses).
* `NUMOBS_MORE` for tracer QSOs that are also other targets [`PR #617`_]:
    * Separate the calculation of `NUMOBS_MORE` into its own function.
    * Consistently use `zcut` = 2.1 to define Lyman-Alpha QSOs.
    * Check tracer QSOs that are other targets drop to `NUMOBS_MORE` = 0.
    * New unit test to enforce that check on such tracer QSOs.
    * New unit test to check BGS always gets `NUMOBS_MORE` = 1 in BRIGHT.
    * Enforce maximum seed in :func:`randoms_in_a_brick_from_edges()`.
* Update masks for QSO Random Forest selection for DR8 [`PR #615`_]
* Add a new notebook tutorial about the Merged Target List [`PR #614`_].
* Recognize (and skip) existing (completed) healpixels when running
  `select_mock_targets` [`PR #591`_].

.. _`issue #349`: https://github.com/desihub/desitarget/issues/349
.. _`issue #486`: https://github.com/desihub/desitarget/issues/486
.. _`issue #534`: https://github.com/desihub/desitarget/issues/534
.. _`PR #591`: https://github.com/desihub/desitarget/pull/591
.. _`PR #614`: https://github.com/desihub/desitarget/pull/614
.. _`PR #615`: https://github.com/desihub/desitarget/pull/615
.. _`PR #617`: https://github.com/desihub/desitarget/pull/617
.. _`PR #619`: https://github.com/desihub/desitarget/pull/619
.. _`PR #621`: https://github.com/desihub/desitarget/pull/621
.. _`PR #622`: https://github.com/desihub/desitarget/pull/622

0.39.0 (2020-05-01)
-------------------

* Help the mocks run on pixel-level imaging data [`PR #611`_]. Includes:
    * New :func:`geomask.get_brick_info()` function to look up the
      brick names associated with each HEALPixel.
    * In :func:`randoms.quantities_at_positions_in_a_brick()`, add a
      `justlist` option to list the (maximal) required input files.
    * Minor bug fixes and documentation updates.
* Update QSO Random Forest selection (and files) for DR8 [`PR #610`_].

.. _`PR #610`: https://github.com/desihub/desitarget/pull/610
.. _`PR #611`: https://github.com/desihub/desitarget/pull/611

0.38.0 (2020-04-23)
-------------------

* Minor updates for latest DR9 imaging versions (dr9f/dr9g) [`PR #607`_].
* Extra columns and features in the random catalogs [`PR #606`_]:
    * Better error messages and defaults for `bin/supplement_randoms`.
    * Don't calculate APFLUX quantities if aprad=0 is passed.
    * Pass the randoms through the `finalize` and `make_mtl` functions:
        * To populate columns needed to run fiberassign on the randoms.
        * Addresses `issue #597`_.
    * Add the `BRICKID` column to the random catalogs.
    * Also add a realistic `TARGETID` (and `RELEASE, BRICK_OBJID`).
    * Recognize failure modes more quickly (and fail more quickly).
    * Write out both "resolve" and "noresolve" (North/South) catalogs.
* Fixes a typo in the priority of MWS_WD_SV targets [`PR #601`_].
* Fixes calc_priority logic for MWS CMX targets [`PR #601`_].
* Separate calc_priority() for CMX into a separate function [`PR #601`_].
* Alter cmx targetmask such that obsconditions can be used to work
  around MWS/BGS conflicts on MWS CMX tiles [`PR #601`_].
* Update test_priorities() for new MWS CMX targets scheme [`PR #601`_].
* Adds SV0_MWS_FAINT bit [`PR #601`_].

.. _`issue #597`: https://github.com/desihub/desitarget/issues/597
.. _`PR #601`: https://github.com/desihub/desitarget/pull/601
.. _`PR #606`: https://github.com/desihub/desitarget/pull/606
.. _`PR #607`: https://github.com/desihub/desitarget/pull/607

0.37.3 (2020-04-15)
-------------------

* Update QA now basemap dependency is removed [`PR #605`_]:
    * Also reintroduce unit tests in `test_qa.py`.
    * basemap dependency was removed in `desiutil PR #141`_

.. _`desiutil PR #141`: https://github.com/desihub/desiutil/pull/141
.. _`PR #605`: https://github.com/desihub/desitarget/pull/605

0.37.2 (2020-04-13)
-------------------

* Fix `select_mock_targets` I/O bug reported in #603 [`PR #604`_].

.. _`PR #604`: https://github.com/desihub/desitarget/pull/604

0.37.1 (2020-04-07)
-------------------

* Fix mock QSO density bug reported in #594 [`PR #602`_].
* Fixes a typo in the priority of MWS_WD_SV targets [`PR #600`_].

.. _`PR #600`: https://github.com/desihub/desitarget/pull/600
.. _`PR #602`: https://github.com/desihub/desitarget/pull/602

0.37.0 (2020-03-12)
-------------------

* Add `SV0_MWS_CLUSTER_` target classes for commissioning [`PR #599`_].
* Flag the high-z quasar selection in CMX (as `SV0_QSO_Z5`) [`PR #598`_].
* Leak of Bright Stars in BGS Main Survey and BGS SV fixed [`PR #596`_].
* Restrict skies to the geometric boundaries of their brick [`PR #595`_].
* Changes in CMX after running code for Mini-SV [`PR #592`_]. Includes:
    * g/G >= 16 for `SV0_BGS`/`SV0_MWS`/`SV0_WD`/`MINI_SV_BGS_BRIGHT`.
    * Remove the LRG `LOWZ_FILLER` class (both in SV and CMX).
    * Mask on `bright` in `MASKBITS` for z~5 QSOs (both in SV and CMX).
    * Remove the 'low quality' (`lowq`) component of `SV0_BGS`.
    * Add optical `MASKBITS` flags for LRGs (in Main Survey, SV and CMX).

.. _`PR #592`: https://github.com/desihub/desitarget/pull/592
.. _`PR #595`: https://github.com/desihub/desitarget/pull/595
.. _`PR #596`: https://github.com/desihub/desitarget/pull/596
.. _`PR #598`: https://github.com/desihub/desitarget/pull/598
.. _`PR #599`: https://github.com/desihub/desitarget/pull/599

0.36.0 (2020-02-16)
-------------------

* Add Main Survey LRG/ELG/QSO/BGS cuts to CMX for Mini-SV [`PR #590`_].
* Cut on NOBS > 0 for QSOs and LRGs for Main Survey and SV [`PR #589`_].
* Fix bug when adding LSLGA galaxies into Main Survey BGS [`PR #588`_]:
    * Catch cases of bytes/str types as well as zero-length strings.
* Noting (here) that we used the BFG to excise lots of junk [`PR #587`_].
* Updates and fixes to QA for DR9 [`PR #584`_]. Includes:
    * Options to pre-process and downsample input files to speed testing.
    * Better labeling of QA output, including cleaning up labeling bugs.
    * Make points in scatter plots black to contrast with blue contours.
    * Smarter clipping of dense pixels in histogram plots and sky maps.
    * Print out densest pixels for each target class, with viewer links.
* Update BGS Main target selection as stated in [`PR #581`_]. Includes:
    * Changes in Fibre Magnitude Cut.
    * LSLGA galaxies manually added to BGS.
        * Future-proof LSLGA object references changing ('L2' --> 'LX').
    * 'REF_CAT' information passed to throught '_prepare_optical_wise'.
* Tune QSO SV selection for both North and South for dr9d [`PR #580`_].

.. _`PR #580`: https://github.com/desihub/desitarget/pull/580
.. _`PR #581`: https://github.com/desihub/desitarget/pull/581
.. _`PR #584`: https://github.com/desihub/desitarget/pull/584
.. _`PR #587`: https://github.com/desihub/desitarget/pull/587
.. _`PR #588`: https://github.com/desihub/desitarget/pull/588
.. _`PR #589`: https://github.com/desihub/desitarget/pull/589
.. _`PR #590`: https://github.com/desihub/desitarget/pull/590

0.35.3 (2020-02-03)
-------------------

* Further fixes for DR9 [`PR #579`_]. Includes:
    * Add ``SERSIC`` columns for the DR9 data model.
    * Read the bricks file in lower-case in :func:`get_brick_info()`:
        * As, during DR9 testing, it's been both upper- and lower-case.
    * Set the default ``nside`` to ``None`` for the randoms:
        * To force the user to choose an ``nside``, or fail otherwise.
    * Fix a numpy future/deprecation warning.
* Load yaml config file safely in ``mpi_select_mock_targets`` [`PR #577`_].
* Fix bugs in updating primary targets with secondary bits set [`PR #574`_].
* Adds more stellar SV targets [`PR #574`_].
* Add LyA features to ``select_mock_targets`` [`PR #565`_].

.. _`PR #565`: https://github.com/desihub/desitarget/pull/565
.. _`PR #574`: https://github.com/desihub/desitarget/pull/574
.. _`PR #577`: https://github.com/desihub/desitarget/pull/577
.. _`PR #579`: https://github.com/desihub/desitarget/pull/579

0.35.2 (2019-12-20)
-------------------

* Fix z~5 QSO bug in CMX/SV0 that was already fixed for SV [`PR #576`_].

.. _`PR #576`: https://github.com/desihub/desitarget/pull/576

0.35.1 (2019-12-16)
-------------------

* Fix bugs triggered by empty files or regions of the sky [`PR #575`_].

.. _`PR #575`: https://github.com/desihub/desitarget/pull/575

0.35.0 (2019-12-15)
-------------------

* Preparation for DR9 [`PR #573`_]. Includes:
    * Update data model, maintaining backwards compatibility with DR8.
    * Don't set the ``SKY`` bit when setting the ``SUPP_SKY`` bit.
    * Users can input a seed (1, 2, 3, etc.) to ``bin/select_randoms``:
        * This user-provided seed is added to the output file name.
        * Facilitates generating a range of numbered random catalogs.
    * Write out final secondaries using :func:`io.find_target_files()`.
* More clean-up of glitches and minor bugs [`PR #570`_]. Includes:
    * Remove Python 3.5 unit tests.
    * Catch AssertionError if NoneType input directory when writing.
        * Later (correctly) updated to AttributeError directly in master.
    * Assert the data model when reading secondary target files.
    * Use io.find_target_files() to name priminfo file for secondaries.
    * Allow N < 16 nodes when bundling files for slurm.
    * Use the DR14Q file for SV, not the DR16Q file.
* Fix bug where wrong SNRs were passed to z~5 QSO selection [`PR #569`_].
* General clean-up of glitches and minor bugs [`PR #564`_]. Includes:
    * Don't include BACKUP targets in the pixweight files.
    * Correctly write all all-sky pixels outside of the Legacy Surveys.
    * Propagate flags like --nosec, --nobackup, --tcnames when bundling.
    * Write --tcnames options to header of output target files.
    * Deprecate the sandbox and file-format-check function.
    * Find LSLGAs using 'L' in `REF_CAT` not 'L2' (to prepare for 'L3').
    * Refactor to guard against future warnings and overflow warnings.
    * Return all HEALpixels at `nside` in :func:`sweep_files_touch_hp()`.
* Strict ``NoneType`` checking and testing for fiberfluxes [`PR #563`_]:
    * Useful to ensure ongoing compatibility with the mocks.
* Bitmasks (1,12,13), rfiberflux cut for BGS Main Survey [`PR #562`_].
* Implement a variety of fixes to `select_mock_targets` [`PR #561`_].
* Fixes and updates to ``secondary.py`` [`PR #530`_]:
    * Fix a bug that led to incorrect ``OBSCONDITIONS`` for secondary-only
      targets.
    * Secondary target properties can override matched primary properties,
      but only for restricted combinations of DESI_TARGET bits (MWS and STD).
* Add stellar SV targets [`PR #530`_]:
    * Add MWS SV target definitions in ``sv1_targetmask`` and ``cuts``.
    * Science WDs are now a secondary target class.
    * Adds a bright limit to the ``MWS-NEARBY`` sample.
    * Add stellar SV secondary targets in ``sv1_targetmask``.
    * Remove the ``BACKSTOP`` secondary bit.

.. _`PR #530`: https://github.com/desihub/desitarget/pull/530
.. _`PR #561`: https://github.com/desihub/desitarget/pull/561
.. _`PR #562`: https://github.com/desihub/desitarget/pull/562
.. _`PR #563`: https://github.com/desihub/desitarget/pull/563
.. _`PR #564`: https://github.com/desihub/desitarget/pull/564
.. _`PR #569`: https://github.com/desihub/desitarget/pull/569
.. _`PR #570`: https://github.com/desihub/desitarget/pull/570
.. _`PR #573`: https://github.com/desihub/desitarget/pull/573

0.34.0 (2019-11-03)
-------------------

* Update SV0 (BGS, ELG, LRG, QSO) classes for commissioning [`PR #560`_].
    * Also add new ``STD_DITHER`` target class for commissioning.
* All-sky/backup targets, new output data model [`PR #558`_]. Includes:
    * Add all-sky/backup/supplemental targets for SV.
    * Add all-sky/backup/supplemental targets for the Main survey.
    * Write dark/bright using, e.g. `targets/dark/targets-*.fits` format.
    * New `targets/targets-supp/targets-*.fits` format for output.
    * Add :func:`io.find_target_files()` to parse output data model.
    * File names now generated automatically in `io.write_*` functions:
        * File-name-generation used by randoms, skies, targets and gfas.
        * `select_*` binaries for these classes use this functionality.
    * Change CMX ``BACKUP_FAINT`` limit to G < 19.

.. _`PR #558`: https://github.com/desihub/desitarget/pull/558
.. _`PR #560`: https://github.com/desihub/desitarget/pull/560

0.33.3 (2019-10-31)
-------------------

* Add cuts for z = 4.3-4.8 quasar into the z5QSO selection [`PR #559`_].

.. _`PR #559`: https://github.com/desihub/desitarget/pull/559

0.33.2 (2019-10-17)
-------------------

* Add FIBERFLUX_IVAR_G/R/Z to mock skies when merging [`PR #556`_].
* Fix minor bugs in `select_mock_targets` [`PR #555`_].
* Update the ELG selections for SV [`PR #553`_]. Includes:
    * Four new bit names:
        * ``ELG_SV_GTOT``, ``ELG_SV_GFIB``.
	* ``ELG_FDR_GTOT``, ``ELG_FDR_GFIB``.
    * Associated new ELG selections with north/south differences.
    * Propagate ``FIBERFLUX_G`` from the sweeps for SV ELG cuts.
    * Increase the default sky densities by a factor of 4x.
    * Relax CMX ``BACKUP_FAINT`` limit to G < 21 to test fiber assign.
* Bright-end ``FIBERFLUX_R`` cut on ``BGS_FAINT_EXT`` in SV [`PR #552`_].
* Update LRG selections for SV [`PR #550`_]. Includes:
    * The zfibermag faint limit is changed from 21.6 to 21.9.
    * IR-selected objects with r-W1>3.1 not subjected to the sliding cut.

.. _`PR #550`: https://github.com/desihub/desitarget/pull/550
.. _`PR #552`: https://github.com/desihub/desitarget/pull/552
.. _`PR #553`: https://github.com/desihub/desitarget/pull/553
.. _`PR #555`: https://github.com/desihub/desitarget/pull/555
.. _`PR #556`: https://github.com/desihub/desitarget/pull/556

0.33.1 (2019-10-13)
-------------------

* Enhancements and on-sky clean-up for SV and CMX [`PR #551`_]. Includes:
    * Add areas contingent on ``MASKBITS`` to the ``pixweight-`` files.
    * Change ``APFLUX`` to ``FIBERFLUX`` for skies and supp-skies.
    * Add new M33 First Light program.
    * Change priorities for the First Light programs.
    * Retain Tycho, and sources with no measured proper motion, in GFAs.
    * Add the ``REF_EPOCH`` column to all target files.

.. _`PR #551`: https://github.com/desihub/desitarget/pull/551

0.33.0 (2019-10-06)
-------------------

* Update skies, GFAs and CMX targets for all-sky observing [`PR #548`_]:
    * Process and output GFAs, skies and CMX targets split by HEALPixel.
    * "bundling" scripts to parallelize GFAs, skies, CMX by HEALPixel.
    * Bundle across all HEALPixels (not just those in the footprint).
    * Add pixel information to file headers for GFAs, skies and CMX.
    * Write all-sky CMX targets separately from in-footprint targets.
    * Add back-up and first light targets for commissioning.
    * New TARGETID encoding scheme for Gaia-only and first light targets.
    * Resolve commissioning targets from the Legacy Surveys.
    * io.read functions can now process SKY and GFA target files.
    * New function to read in targets restricted to a set of DESI tiles.
    * Implement Boris Gaensicke's geographical cuts for Gaia.
    * Update unit tests to use DR8 files.
* Further updates to changes in `PR #531`_, [`PR #544`_]. Includes:
    * A `--writeall` option to `select_secondary` writes a unified target
      file without the BRIGHT/DARK split, as for `select_targets`
    * Removes duplicate secondaries that arise from multiple matches to
      one primary and secondary targets appearing in more than one input
      file. The duplciate with highest `PRIORTIY_INIT` is retained.
* Update mocks to match latest data-based targets catalogs [`PR #543`_].
* Add new redshift 5 (``QSO_Z5``) SV QSO selection [`PR #539`_]. Also:
    * Remove all Tycho and LSLGA sources from the GFA catalog.
    * Minor improvements to documentation for secondary targets.
    * Use N/S bricks for skies when S/N bricks aren't available.
* Tune, high-z, faint (``QSO_HZ_F``) SV QSO selection [`PR #538`_]
* Use ``SPECTYPE`` from ``zcat`` to set ``NUMOBS_MORE`` [`PR #537`_]:
    * Updates behavior for tracer QSOs vs. LyA QSOs in MTL.
* Update LRG selections for DR8 [`PR #532`_]. Includes:
    * New LRG selection for SV with fewer bits.
    * New ``LOWZ_FILLER`` class for SV.
    * Add LRG 4PASS and 8PASS bits/classes using cuts on ``FLUX_Z``.
    * New and simplified LRG selection for the Main Survey.
    * Deprecate Main Survey 1PASS/2PASS LRGs, all LRGs now have one pass.
    * Deprecate some very old code in :mod:`desitarget.targets`.
* Finalize secondaries, add BRIGHT/DARK split [`PR #531`_]. Includes:
    * Updated data model for secondaries.
    * New secondary output columns (``OBSCONDITIONS``, proper motions).
    * Add a cached file of primary TARGETIDs to prevent duplicates.
    * Create a more reproducible TARGETID for secondaries.
    * Automatically write secondaries split by BRIGHT/DARK.
    * Add option to pass secondary file in MTL.
    * Insist on observing layer/conditions for MTL:
        * Ensures correct behavior for dark targets in bright time...
	      * ...and bright-time targets observed in dark-time.
    * Minor update to the ``MWS_BROAD`` class.
* Add info on versioning, main_cmx_or_sv to bitmask notebook [`PR #527`_]

.. _`PR #527`: https://github.com/desihub/desitarget/pull/527
.. _`PR #531`: https://github.com/desihub/desitarget/pull/531
.. _`PR #532`: https://github.com/desihub/desitarget/pull/532
.. _`PR #537`: https://github.com/desihub/desitarget/pull/537
.. _`PR #538`: https://github.com/desihub/desitarget/pull/538
.. _`PR #539`: https://github.com/desihub/desitarget/pull/539
.. _`PR #543`: https://github.com/desihub/desitarget/pull/543
.. _`PR #544`: https://github.com/desihub/desitarget/pull/544
.. _`PR #548`: https://github.com/desihub/desitarget/pull/548

0.32.0 (2019-08-07)
-------------------

* Add URAT catalog information [`PR #526`_]. Includes:
    * New module to retrieve URAT data from Vizier and reformat it.
    * Code to match RAs/Decs to URAT, as part of that new URAT module.
    * Substitute URAT PMs for GFAs where Gaia has not yet measured PMs.
* Update CMX and Main Survey target classes [`PR #525`_]. Includes:
    * New ``SV0_WD``, ``SV0_STD_FAINT`` target classes for commissioning.
    * Mild updates to ``SV0_BGS`` and ``SV0_MWS`` for commissioning.
    * New ``BGS_FAINT_HIP`` (high-priority BGS) Main Survey class.
    * Explicit checking on ``ASTROMETRIC_PARAMS_SOLVED`` for MWS targets.
    * Add 3-sigma parallax slop in ``MWS_MAIN`` survey target class.
* Add ``OBSCONDITIONS`` to target files [`PR #523`_] Also includes:
    * Split target files explicitly into bright and "graydark" surveys.
    * Default to such a file-spilt for SV and Main (not for cmx).
    * Adds an informational bit for supplemental sky locations.
* Use ``MASKBITS`` instead of ``BRIGHTSTARINBLOB`` [`PR #521`_]. Also:
    * Extra options and checks when making and vetting bundling scripts.
    * Option to turn off commissioning QSO cuts to speed unit tests.
* Add ELG/LRG/QSO/STD selection cuts for commissioning [`PR #519`_].
* Add full set of columns to supplemental skies file [`PR #518`_].
* Fix some corner cases when reading HEALPixel-split files [`PR #518`_].

.. _`PR #518`: https://github.com/desihub/desitarget/pull/518
.. _`PR #519`: https://github.com/desihub/desitarget/pull/519
.. _`PR #521`: https://github.com/desihub/desitarget/pull/521
.. _`PR #523`: https://github.com/desihub/desitarget/pull/523
.. _`PR #525`: https://github.com/desihub/desitarget/pull/525
.. _`PR #526`: https://github.com/desihub/desitarget/pull/526

0.31.1 (2019-07-05)
-------------------

* Pass Gaia astrometric excess noise in cmx MWS SV0 [`PR #516`_].

.. _`PR #516`: https://github.com/desihub/desitarget/pull/516

0.31.0 (2019-06-30)
-------------------

* ``MASKBITS`` of ``BAILOUT`` for randoms when no file is found [`PR #515`_].
* Near-trivial fix for an unintended change to the isELG API introduced in `PR
  #513`_ [`PR #514`_].
* Preliminary ELG cuts for DR8 imaging for main and SV [`PR #513`_].
    * Don't deprecate wider SV bits, yet, ELGs may still need them.
* Further updates to generating randoms for DR8. [`PR #512`_]. Includes:
    * Add WISE depth maps to random catalogs and pixweight files.
    * Code to generate additional supplemental randoms catalogs.
        * Supplemental, here, means (all-sky) outside of the footprint.
    * Executable to split a random catalog into N smaller catalogs.
    * Fixes a bug in :func:`targets.main_cmx_or_sv()`.
        * Secondary columns now aren't the default if rename is ``True``.
    * Better aligns data model with expected DR8 directory structure.
        * Also fixes directory-not-found bugs when generating skies.
* Add "supplemental" (outside-of-footprint) skies [`PR #510`_]:
    * Randomly populates sky area beyond some minimum Dec and Galactic b.
    * Then avoids all Gaia sources at some specified radius.
    * Fixes a bug where :func:`geomask.hp_in_box` used geodesics for Dec.
        * Dec cuts should be small circles, not geodesics.
* First implementation for secondary targets [`PR #507`_]. Includes:
    * Framework and design for secondary targeting process.
    * Works automatically for both Main Survey and SV files.
    * New bitmasks for secondaries that populate ``SCND_TARGET`` column.
        * can have any ``PRIORITY_INIT`` and ``NUMOBS_INIT``.
    * A reserved "veto" bit to categorically reject targets.
    * Rigorous checking of file formats...
        * ...and that files correspond to secondary bits.
    * Example files and file structure (at NERSC) in ``SCND_DIR``.
        * /project/projectdirs/desi/target/secondary.
    * Secondary targets are matched to primary targets on RA/Dec.
        * unless a (per-source) ``OVERRIDE`` column is set to ``True``.
    * Secondary-primary matches share the primary ``TARGETID``.
    * Non-matches and overrides have their own ``TARGETID``.
        * with ``RELEASE == 0``.
    * Non-override secondary targets are also matched to themselves.
        * ``TARGETID`` and ``SCND_TARGET`` correspond for matches.

.. _`PR #507`: https://github.com/desihub/desitarget/pull/507
.. _`PR #510`: https://github.com/desihub/desitarget/pull/510
.. _`PR #512`: https://github.com/desihub/desitarget/pull/512
.. _`PR #513`: https://github.com/desihub/desitarget/pull/513
.. _`PR #514`: https://github.com/desihub/desitarget/pull/514
.. _`PR #515`: https://github.com/desihub/desitarget/pull/515

0.30.1 (2019-06-18)
-------------------

* Fix normalization bug in QSO tracer/Lya mock target densities [`PR #509`_].
* Tune "Northern" QSO selection and color shifts for Main and SV [`PR #506`_]
* Follow-up PR to `PR #496`_ with two changes and bug fixes [`PR #505`_]:
    * Select QSO targets using random forest by default.
    * Bug fix: Correctly populate ``REF_CAT`` column (needed to correctly set
      MWS targeting bits).

.. _`PR #505`: https://github.com/desihub/desitarget/pull/505
.. _`PR #506`: https://github.com/desihub/desitarget/pull/506
.. _`PR #509`: https://github.com/desihub/desitarget/pull/509

0.30.0 (2019-05-30)
-------------------

* Drop Gaia fields with np.rfn to fix Python 3.6/macOS bug [`PR #502`_].
* Apply the same declination cut to the mocks as to the data [`PR #501`_].
* Add information to GFA files [`PR #498`_]. Includes:
    * Add columns ``PARALLAX``, ``PARALLAX_IVAR``, ``REF_EPOCH``.
    * Remove ``REF_EPOCH`` from GFA file header, as it's now a column.
    * Sensible defaults for Gaia-only ``REF_EPOCH``, ``RA/DEC_IVAR``.
    * Use fitsio.read() instead of :func:`desitarget.io.read_tractor()`.
        * It's faster and special handling of input files isn't needed.
* General clean-up of target selection code [`PR #497`_]. Includes:
    * Deprecate old functions in :mod:`desitarget.gfa`.
    * Greatly simplify :func:`io.read_tractor`.
        * Backwards-compatability is now only guaranteed for DR6-8.
    * Guard against warnings (e.g. divide-by-zero) in cuts and SV cuts.
    * Default to only passing North (S) sources through North (S) cuts.
        * Retain previous behavior if ``--noresolve`` flag is passed.
* Add SV support to select_mock_targets [`PR #496`_]
* A few more updates and enhancements for DR8 [`PR #494`_]. Includes:
    * Add ``WISEMASK_W1`` and ``WISEMASK_W2`` to random catalogs.
    * Deprecate ``BRIGHTBLOB`` in favor of ``MASKBITS`` for targets.
    * Add ``qso_selection==colorcuts`` in :func:`set_target_bits.sv1_cuts`
        * This should facilitate QSO selection for SV mocks.
* Add ``REF_CAT`` and Gaia BP and RP mags and errors to GFAs [`PR #493`_].
* Minor bug fix in how `select_mock_targets` handles Lya targets [`PR #444`_].
* Further updates and enhancements for DR8 [`PR #490`_]. Includes:
    * Resolve sky locations and SV targets in North/South regions.
    * Update sky and SV slurming for DR8-style input (two directories).
    * Write both of two input directories to output file headers.
    * Parallelize plot production to speed-up QA by factors of 8.
    * Add ``PSFSIZE`` to randoms, pixweight maps and QA plots.
    * QA and pixweight maps work fully for SV-style files and bits.
    * Pixweight code can now take HEALpixel-split targets as input.
    * Add aperture-photometered background flux to randoms catalogs.
    * Additional unit test module (:func:`test.test_geomask`).
    * Deprecate `make_hpx_density_file`; use `make_imaging_weight_map`.
    * :func:`io.read_targets_in_a_box` can now read headers.
    * Update unit test data for new DR8 columns and functionality.
* Update QSO targeting algorithms for DR8 [`PR #489`_]. Includes:
    * Update baseline quasar selection for the main survey.
    * Update QSO bits and selection algorithms for SV.
* Remove GFA/Gaia duplicates on ``REF_ID`` not ``BRICKID`` [`PR #488`_].
* Various bug and feature fixes [`PR #484`_]. Includes:
    * Fix crash when using sv_select_targets with `--tcnames`.
    * Only import matplotlib where explicitly needed.
* Update `select_mock_targets` to (current) DR8 data model [`PR #480`_].

.. _`PR #444`: https://github.com/desihub/desitarget/pull/444
.. _`PR #480`: https://github.com/desihub/desitarget/pull/480
.. _`PR #484`: https://github.com/desihub/desitarget/pull/484
.. _`PR #488`: https://github.com/desihub/desitarget/pull/488
.. _`PR #489`: https://github.com/desihub/desitarget/pull/489
.. _`PR #490`: https://github.com/desihub/desitarget/pull/490
.. _`PR #493`: https://github.com/desihub/desitarget/pull/493
.. _`PR #494`: https://github.com/desihub/desitarget/pull/494
.. _`PR #496`: https://github.com/desihub/desitarget/pull/496
.. _`PR #497`: https://github.com/desihub/desitarget/pull/497
.. _`PR #498`: https://github.com/desihub/desitarget/pull/498
.. _`PR #501`: https://github.com/desihub/desitarget/pull/501
.. _`PR #502`: https://github.com/desihub/desitarget/pull/502

0.29.1 (2019-03-26)
-------------------

* Add ``REF_CAT``, ``WISEMASK_W1/W2`` to DR8 data model [`PR #479`_].
* Use speed of light from scipy [`PR #478`_].

.. _`PR #478`: https://github.com/desihub/desitarget/pull/478
.. _`PR #479`: https://github.com/desihub/desitarget/pull/479

0.29.0 (2019-03-22)
-------------------

* Update SV selection for DR8 [`PR #477`_]. Includes:
    * New SV targeting bits for QSOs and LRGs.
    * New SV selection algorithms for QSOs, ELGs and LRGs.
    * MTL fixes to handle SV LRGs (which are now not 1PASS/2PASS).
    * QA can now interpret HEALPixel-split targeting files.
    * Updated test files for the quasi-DR8 imaging data model.
    * SKY and BAD_SKY added to commissioning bits yaml file.
    * Randoms in overlap regions, and for DR8 dual directory structure.
    * Write overlap regions in addition to resolve for targets/randoms.
* Change instances of `yaml.load` to `yaml.safe_load` [`PR #475`_].
* Fix Gaia files format in doc string (healpix not healpy) [`PR #474`_].
* Write Gaia morphologies and allow custom tilings for GFAs [`PR #467`_].
* Initial updates for DR8 [`PR #466`_]. Includes:
    * DR8 data model updates (e.g BRIGHTSTARBLOB -> bitmask BRIGHTBLOB).
    * Apply resolve capability to targets and randoms.
    * Handle BASS/MzLS and DECaLS existing in the same input directory.
* New resolve capability for post-DR7 imaging [`PR #462`_]. Includes:
    * Add ``RELEASE`` to GFA data model to help resolve duplicates.
    * Resolve N/S duplicates by combining ``RELEASE`` and areal cuts.
    * Apply the new resolve code (:func:`targets.resolve`) to GFAs.
    * Deprecate Gaia-matching code for GFAs, as we no longer need it.
* Add code to select GFAs for cmx across wider sky areas [`PR #461`_].

.. _`PR #461`: https://github.com/desihub/desitarget/pull/461
.. _`PR #462`: https://github.com/desihub/desitarget/pull/462
.. _`PR #466`: https://github.com/desihub/desitarget/pull/466
.. _`PR #467`: https://github.com/desihub/desitarget/pull/467
.. _`PR #474`: https://github.com/desihub/desitarget/pull/474
.. _`PR #475`: https://github.com/desihub/desitarget/pull/475
.. _`PR #477`: https://github.com/desihub/desitarget/pull/477

0.28.0 (2019-02-28)
-------------------

* `desitarget.mock.build.targets_truth` fixes for new priority calcs [`PR #460`_].
* Updates to GFAs and skies for some cmx issues [`PR #459`_]. Includes:
    * Assign ``BADSKY`` using ``BLOBDIST`` rather than aperture fluxes.
    * Increase default density at which sky locations are generated.
    * Store only aperture fluxes that match the DESI fiber radius.
    * Ensure GFAs exist throughout the spectroscopic footprint.
* Refactor SV/main targeting for spatial queries [`PR #458`_]. Includes:
    * Many new spatial query capabilities in :mod:`desitarget.geomask`.
    * Parallelize target selection by splitting across HEALPixels.
    * Wrappers to read in HEALPix-split target files split by:
        * HEALPixels, RA/Dec boxes, RA/Dec/radius caps, column names.
    * Only process subsets of targets in regions of space, again including:
        * HEALPixels, RA/Dec boxes, RA/Dec/radius caps.
    * New unit tests to check these spatial queries.
    * Updated notebook including tutorials on spatial queries.
* Update the SV selections for BGS [`PR #457`_].
* Update MTL to work for SV0-like cmx and SV1 tables [`PR #456`_]. Includes:
    * Make SUBPRIORITY a random number (0->1) in skies output.
    * New :func:`targets.main_cmx_or_sv` to parse flavor of survey.
    * Update :func:`targets.calc_priority` for SV0-like cmx and SV1 inputs.
    * :func:`mtl.make_mtl` can now process SV0-like cmx and SV1 inputs.
    * New unit tests for SV0-like cmx and SV1 inputs to MTL.
* Deprecate :func:`targets.calc_priority` that had table copy [`PR #452`_].
* Update SV QSO selections, add seed and DUST_DIR for randoms [`PR #449`_].
* Style changes to conform to PEP 8 [`PR #446`_], [`PR #447`_], [`PR #448`_].

.. _`PR #446`: https://github.com/desihub/desitarget/pull/446
.. _`PR #447`: https://github.com/desihub/desitarget/pull/447
.. _`PR #448`: https://github.com/desihub/desitarget/pull/448
.. _`PR #449`: https://github.com/desihub/desitarget/pull/449
.. _`PR #452`: https://github.com/desihub/desitarget/pull/452
.. _`PR #456`: https://github.com/desihub/desitarget/pull/456
.. _`PR #457`: https://github.com/desihub/desitarget/pull/457
.. _`PR #458`: https://github.com/desihub/desitarget/pull/458
.. _`PR #459`: https://github.com/desihub/desitarget/pull/459
.. _`PR #460`: https://github.com/desihub/desitarget/pull/460

0.27.0 (2018-12-14)
-------------------

* Remove reliance on Legacy Surveys for Gaia data [`PR #438`_]. Includes:
    * Use ``$GAIA_DIR`` environment variable instead of passing a directory.
    * Functions to wget Gaia DR2 CSV files and convert them to FITS.
    * Function to reorganize Gaia FITS files into (NESTED) HEALPixels.
    * Use the NESTED HEALPix scheme for Gaia files throughout desitarget.
    * Change output column ``TYPE`` to ``MORPHTYPE`` for GFAs.
* Move `select-mock-targets.yaml` configuration file to an installable location
  for use by `desitest` [`PR #436`_].
* Significant enhancement and refactor of `select_mock_targets` to include
  stellar and extragalactic contaminants [`PR #427`_].

.. _`PR #427`: https://github.com/desihub/desitarget/pull/427
.. _`PR #436`: https://github.com/desihub/desitarget/pull/436
.. _`PR #438`: https://github.com/desihub/desitarget/pull/438

0.26.0 (2018-12-11)
-------------------

* Refactor QSO color cuts and add hard r > 17.5 limit [`PR #433`_].
* Refactor of MTL and MTL-related enhancements [`PR #429`_]. Includes:
    * Use targets file `NUMOBS_INIT` not :func:`targets.calc_numobs`.
    * Use targets file `PRIORITY_INIT` not :func:`targets.calc_priority`.
    * Remove table copies from :mod:`desitarget.mtl` to use less memory.
    * New function :func:`targets.calc_priority_no_table` to use less memory.
    * Set informational (`NORTH/SOUTH`) bits to 0 `PRIORITY` and `NUMOBS`.
    * Set priorities using `LRG_1PASS/2PASS` bits rather than on `LRG`.
* Minor updates to `select_mock_targets` [`PR #425`_].
    * Use pre-computed template photometry (requires `v3.1` basis templates).
    * Include MW dust extinction in the spectra.
    * Randomly assign a radial velocity to superfaint mock targets.
* Update default mock catalogs used by `select_mock_targets` [`PR #424`_]
* Update Random Forests for DR7 quasar selection [`PR #423`_]
* Fix bugs in main MWS selections [`PR #422`_].
* Fix `python setup.py install` for cmx and sv1 directories [`PR #421`_].
* More updates to target classes, mainly for SV [`PR #418`_]. Includes:
    * First full implementations of `QSO`, `LRG`, `ELG`, and `STD` for SV.
    * Update and refactor of `MWS` and `BGS` classes for the main survey.
    * Change name of main survey `MWS_MAIN` class to `MWS_BROAD`.
    * Augment QA code to handle SV sub-classes such as `ELG_FDR_FAINT`.

.. _`PR #418`: https://github.com/desihub/desitarget/pull/418
.. _`PR #421`: https://github.com/desihub/desitarget/pull/421
.. _`PR #422`: https://github.com/desihub/desitarget/pull/422
.. _`PR #423`: https://github.com/desihub/desitarget/pull/423
.. _`PR #424`: https://github.com/desihub/desitarget/pull/424
.. _`PR #425`: https://github.com/desihub/desitarget/pull/425
.. _`PR #429`: https://github.com/desihub/desitarget/pull/429
.. _`PR #433`: https://github.com/desihub/desitarget/pull/433

0.25.0 (2018-11-07)
-------------------

* Randomize mock ordering for Dark Sky mocks which aren't random [`PR #416`_].
* Updates to several target classes [`PR #408`_]. Includes:
    * Refactor of the `ELG` and `MWS_MAIN` selection algorithms.
    * Update of the `ELG` and `MWS_MAIN` selection cuts.
    * Change `MWS_WD` priority to be higher than that of `BGS` target classes.
    * Set skies to `BAD` only if both g-band and r-band are missing.
* Refactor of BGS selections to separate masking and color cuts [`PR #407`_].
* Quicksurvey MTL fix [`PR #405`_].
* Mocks use QSO color cuts instead of random forest [`PR #403`_].
* Updates to Bright Galaxy Survey and QSO selections [`PR #402`_]. Includes:
    * Updates to `BGS_FAINT` and `BGS_BRIGHT` target selections.
    * New `BGS_WISE` selection and implementation.
    * New data model columns `BRIGHTSTARINBLOB` and `FRACIN_`.
    * Add cut on `BRIGHTSTARINBLOB` to QSO selection.
    * Modify I/O to retain (some) backwards-compatibility between DR6 and DR7.
    * Updated unit test example files with appropriate columns.
    * Speed-up of `cuts` unit tests without loss of coverage.
* Updated mock sky catalog with positions over a larger footprint [`PR #398`_].
* Major update to `select_mock_targets` to use the latest (v3.0) basis
  templates [`PR #395`_].
* Propagate per-class truth HDUs into final merged truth file [`PR #393`_].
* Incorporate simple WISE depth model in `select_mock_targets` which depends on
  ecliptic latitude [`PR #391`_].

.. _`PR #391`: https://github.com/desihub/desitarget/pull/391
.. _`PR #393`: https://github.com/desihub/desitarget/pull/393
.. _`PR #395`: https://github.com/desihub/desitarget/pull/395
.. _`PR #398`: https://github.com/desihub/desitarget/pull/398
.. _`PR #402`: https://github.com/desihub/desitarget/pull/402
.. _`PR #403`: https://github.com/desihub/desitarget/pull/403
.. _`PR #405`: https://github.com/desihub/desitarget/pull/405
.. _`PR #407`: https://github.com/desihub/desitarget/pull/407
.. _`PR #408`: https://github.com/desihub/desitarget/pull/408
.. _`PR #416`: https://github.com/desihub/desitarget/pull/416

0.24.0 (2018-09-26)
-------------------

* Fix bug in code that produces data for unit tests [`PR #387`_].
* Rescale spectral parameters when generating and querying kd-trees in
  `select_mock_targets` [`PR #386`_].
* Bug fixes: [`PR #383`_].
    * Use `parallax_err` when selecting `MWS_NEARBY` targets.
    * In `select_mock_targets` do not use Galaxia to select WDs and 100pc
      targets.
* Refactor QA to work with commissioning and SV files and add (first) unit tests
  for QA. [`PR #382`_].
* Estimate FIBERFLUX_[G,R,Z] for mock targets. [`PR #381`_].
* First fully working version of SV code [`PR #380`_]. Includes:
    * (Almost) the only evolving part of the code for SV is now the cuts.
    * Unit tests for SV that should be easy to maintain.
    * Bit and column setting for SV that should be maintainable.
    * SV0 (commissioning) MWS cuts.
    * Updated STD cuts to fix a `fracmasked` typo.
    * Alterations to Travis coverage to exclude some external code.
* Fix a bug which resulted in far too few standard stars being selected in the
  mocks [`PR #378`_].
* Fix a bug in how the `objtruth` tables are written out to by
  `select_mock_targets` [`PR #374`_].
* Remove Python 2.7 from Travis, add an allowed-to-fail PEP 8 check [`PR #373`_].
* Function to read ``RA``, ``DEC`` from  non-standard external files [`PR #372`_].
* Update the data model for output target files [`PR #372`_]:
    * Change ``TYPE`` to ``MORPHTYPE``.
    * Add ``EBV``, ``FIBERFLUX_G,R,Z`` and ``FIBERTOTFLUX_G,R,Z``.
* Additional commissioning (cmx) classes and priorities [`PR #370`_]. Includes:
    * New functions to define several more commissioning classes.
    * A ``$CMX_DIR`` to contain files of cmx sources to which to match.
    * An example ``$CMX_DIR`` is ``/project/projectdirs/desi/target/cmx_files``.
    * Functionality to reset initial priorities for commissioning targets.
    * Downloading fitsio using pip/astropy to fix Travis.
* Significant enhancement of `select_mock_targets` (see PR for details) [`PR
  #368`_].
* Include per-band number counts for targets on the QA pages [`PR #367`_].
* Use new :func:`desiutil.dust.SFDMap` module [`PR #366`_].
* Set the ``STD_WD`` bit (it's identical to the ``MWS_WD`` bit) [`PR #364`_].
* Add notebook for generating Gaussian mixture models from DR7 photometry and
  morphologies of ELG, LRG, and BGS targets [`PR #363`_ and `PR #365`_].
* Make commissioning (cmx) target selection fully functional [`PR #359`_]. Includes:
    * Initial target selection algorithms.
    * First unit tests for cmx (> 90% coverage).
    * ``SV_TARGET`` and ``CMX_TARGET`` as output columns instead of as a bit.
* Remove "legacy" code in QA [`PR #359`_].
    * Weight maps can now be made with :func:`desitarget.randoms.pixmap`.
* Add isELG_colors functions [`PR #357`_].
* Adapt cuts.isSTD_colors to deal with different north/south color-cuts [`PR
  #355`_].
* Refactor to allow separate commissioning and SV target selections [`PR #346`_]:
    * Added ``sv`` and ``commissioning`` directories.
    * New infrastructure to have different cuts for SV and commissioning:
        * separate target masks (e.g. ``sv/data/sv_targetmask.yaml``).
        * separate cuts modules (e.g. ``sv_cuts.py``).
    * Added executables for SV/commissioning (e.g. ``select_sv_targets``).
    * Initial ``NUMOBS`` and ``PRIORITY`` added as columns in ``targets-`` files.
    * Initial ``NUMOBS`` is now hardcoded in target masks, instead of being set by MTL.
    * ``SV`` bits added to target masks to track if targets are from SV/comm/main.
    * sv/comm/main can now be written to the header of the ``targets-`` files.
    * ``SUBPRIORITY`` is set when writing targets to facilitate reproducibility.
* Set ``NUMOBS`` for LRGs in MTL using target bits instead of magnitude [`PR #345`_].
* Update GFA targets [`PR #342`_]:
    * Handle reading Gaia from sweeps as well as matching. Default to *not* matching.
    * Makes Gaia matching radius stricter to return only the best Gaia objects.
    * Retains Gaia RA/Dec when matching, instead of RA/Dec from sweeps.
    * Fixes a bug where Gaia objects in some HEALPixels weren't being read.
    * Add Gaia epoch to the GFA file header (still needs passed from the sweeps).

.. _`PR #342`: https://github.com/desihub/desitarget/pull/342
.. _`PR #345`: https://github.com/desihub/desitarget/pull/345
.. _`PR #346`: https://github.com/desihub/desitarget/pull/346
.. _`PR #355`: https://github.com/desihub/desitarget/pull/355
.. _`PR #357`: https://github.com/desihub/desitarget/pull/357
.. _`PR #359`: https://github.com/desihub/desitarget/pull/359
.. _`PR #363`: https://github.com/desihub/desitarget/pull/363
.. _`PR #364`: https://github.com/desihub/desitarget/pull/364
.. _`PR #365`: https://github.com/desihub/desitarget/pull/365
.. _`PR #366`: https://github.com/desihub/desitarget/pull/366
.. _`PR #367`: https://github.com/desihub/desitarget/pull/367
.. _`PR #368`: https://github.com/desihub/desitarget/pull/368
.. _`PR #370`: https://github.com/desihub/desitarget/pull/370
.. _`PR #372`: https://github.com/desihub/desitarget/pull/372
.. _`PR #373`: https://github.com/desihub/desitarget/pull/373
.. _`PR #374`: https://github.com/desihub/desitarget/pull/374
.. _`PR #378`: https://github.com/desihub/desitarget/pull/378
.. _`PR #380`: https://github.com/desihub/desitarget/pull/380
.. _`PR #381`: https://github.com/desihub/desitarget/pull/381
.. _`PR #382`: https://github.com/desihub/desitarget/pull/382
.. _`PR #383`: https://github.com/desihub/desitarget/pull/383
.. _`PR #386`: https://github.com/desihub/desitarget/pull/386
.. _`PR #387`: https://github.com/desihub/desitarget/pull/387

0.23.0 (2018-08-09)
-------------------

Includes non-backwards compatible changes to standard star bit names.

* STD/STD_FSTAR -> STD_FAINT, with corresponding fixes for mocks [`PR #341`_].
* Match sweeps to Gaia and write new sweeps with Gaia columns [`PR #340`_]:
   * Also add ``BRIGHTSTARINBLOB`` (if available) to target output files.
   * And include a flag to call STD star cuts function without Gaia columns.

.. _`PR #340`: https://github.com/desihub/desitarget/pull/340
.. _`PR #341`: https://github.com/desihub/desitarget/pull/341

0.22.0 (2018-08-03)
-------------------

Includes non-backwards compatible changes to standard star target mask
bit names and selection function names.

* Produce current sets of target bits for DR7 [`PR #338`_]:
   * Update the ``LRG``, ``QSO``, ``STD`` and ``MWS`` algorithms to align with the `wiki`_.
   * In particular, major updates to the ``STD`` and ``MWS`` selections.
   * Don't match to Gaia by default, only if requested.
   * Maintain capability to match to Gaia if needed for earlier Data Releases.
   * Run subsets of target classes by passing, e.g.. ``--tcnames STD,QSO``.
   * Update unit test files to not rely on Gaia.
   * Bring Data Model into agreement with Legacy Surveys sweeps files.
   * Rename ``FSTD`` to be ``STD`` throughout.
   * QA fails gracefully if weight maps for  systematics aren't passed.

.. _`wiki`: https://desi.lbl.gov/trac/wiki/TargetSelectionWG/TargetSelection
.. _`PR #338`: https://github.com/desihub/desitarget/pull/338

0.21.1 (2018-07-26)
-------------------

* Update the schema for target selection QA [`PR #334`_]:
   * Sample imaging pixels from the Legacy Surveys to make random catalogs.
   * Add E(B-V) from SFD maps and stellar densities from Gaia to the randoms.
   * Sample randoms to make HEALpixel maps of systematics and target densities.
   * Sample randoms in HEALPixels to precisely estimate imaging footprint areas.
   * Make several new systematics plots.
   * Make new plots of parallax and proper motion information from Gaia.

.. _`PR #334`: https://github.com/desihub/desitarget/pull/334

0.21.0 (2018-07-18)
-------------------

* Fix bug when generating targeting QA for mock catalogs [`PR #332`_].
* Add support for GAMA/BGS mocks and new calib_only option in
  `mock.targets_truth` [`PR #331`_].
* Add ``RA_IVAR`` and ``DEC_IVAR`` to the GFA Data Model [`PR #329`_].
* Update the Gaia Data Model [`PR #327`_]:
   * Output columns formatted as expected downstream for GFA assignment.
   * Align Gaia Data Model in matching and I/O with the Legacy Surveys.
* Allow environment variables in select_mock_targets config file [`PR #325`_].
* First version of Milky Way Survey selection [`PR #324`_]:
   * Catalog-matches to Gaia using :mod:`desitarget.gaimatch`.
   * Sets MWS_MAIN, MWS_WD and MWS_NEARBY bits.
   * Makes individual QA pages for MWS (and other) bits.
* Change GFA selection to be Gaia-based [`PR #322`_]:
   * Update the ``select_gfas`` binary to draw from Gaia DR2.
   * Parallelize across sweeps files to add fluxes from the Legacy Surveys.
   * Gather all Gaia objects to some magnitude limit in the sweeps areas.
* Add :mod:`desitarget.gaimatch` for matching to Gaia [`PR #322`_]:
   * Can perform object-to-object matching between Gaia and the sweeps.
   * Can, in addition, retain all Gaia objects in an RA/Dec box.
* Mock targets bug fixes [`PR #318`_].
* Add missing GMM files to installations [`PR #316`_].
* Introduction of pixel-level creation of sky locations [`PR #313`_]:
   * Significant update of :mod:`desitarget.skyfibers`
   * :mod:`desitarget.skyutilities.astrometry` to remove ``astrometry.net`` dependency.
   * :mod:`desitarget.skyutilities.legacypipe` to remove ``legacypipe`` dependency.
   * Grids sky locations by applying a binary erosion to imaging blob maps.
   * Sinks apertures at the resulting sky locations to derive flux estimates.
   * Sets the ``BAD_SKY`` bit using high flux levels in those apertures.
   * :func:`desitarget.skyfibers.bundle_bricks` to write a slurm script.
   * Parallelizes via HEALPixels to run in a few hours on interactive nodes.
   * Adds the ``select_skies`` binary to run from the command line.
   * Includes ``gather_skies`` binary to collect results from parallelization.
   * Adds functionality to plot good/bad skies against Legacy Survey images.
* select_mock_targets full footprint updates [`PR #312`_].
* QA fix for testing without healpix weight map [`PR #311`_].
* New QSO random forest [`PR #309`_].
* Restore the no-spectra option of select_mock_targets, for use with quicksurvey
  [`PR #307`_].
* Better handling of imaging survey areas for QA [`PR #304`_]:
   * :mod:`desitarget.imagefootprint` to build HEALPix weight maps of imaging.
   * Executable (bin) interface to make weight maps from the command line.
   * :mod:`desitarget.io` loader to resample maps to any HEALPix `nside`.
   * Update :mod:`desitarget.QA` to handle new imaging area weight maps.
* Improve north/south split functions for LRG and QSO color cuts [`PR #302`_].
* Minor QA and selection cuts updates [`PR #297`_]:
   * QA matrix of target densities selected in multiple classes.
   * Functions to allow different north/south selections for LRGs.

.. _`PR #297`: https://github.com/desihub/desitarget/pull/297
.. _`PR #302`: https://github.com/desihub/desitarget/pull/302
.. _`PR #304`: https://github.com/desihub/desitarget/pull/304
.. _`PR #307`: https://github.com/desihub/desitarget/pull/307
.. _`PR #309`: https://github.com/desihub/desitarget/pull/309
.. _`PR #311`: https://github.com/desihub/desitarget/pull/311
.. _`PR #312`: https://github.com/desihub/desitarget/pull/312
.. _`PR #313`: https://github.com/desihub/desitarget/pull/313
.. _`PR #316`: https://github.com/desihub/desitarget/pull/316
.. _`PR #318`: https://github.com/desihub/desitarget/pull/318
.. _`PR #322`: https://github.com/desihub/desitarget/pull/322
.. _`PR #324`: https://github.com/desihub/desitarget/pull/324
.. _`PR #325`: https://github.com/desihub/desitarget/pull/325
.. _`PR #327`: https://github.com/desihub/desitarget/pull/327
.. _`PR #329`: https://github.com/desihub/desitarget/pull/329
.. _`PR #331`: https://github.com/desihub/desitarget/pull/331
.. _`PR #332`: https://github.com/desihub/desitarget/pull/332

0.20.1 (2018-03-29)
-------------------

* Add a bright (g>21) flux cut for ELGs. [`PR #296`_].

.. _`PR #296`: https://github.com/desihub/desitarget/pull/296

0.20.0 (2018-03-24)
-------------------

* Added compare_target_qa script [`PR #289`_].
* Astropy 2.x compatibility [`PR #291`_].
* Update of sky selection code [`PR #290`_]. Includes:
   * Use the :mod:`desitarget.brightmask` formalism to speed calculations.
   * Pass around a magnitude limit on masks from the sweeps (to better
     avoid only objects that are genuinely detected in the sweeps).
   * Reduce the default margin to produce ~1700 sky positions per sq. deg.
* Retuning of DR6 target densities [`PR #294`_]. Includes:
   * Tweaking the QSO random forest probability.
   * Adding a new ELG selection for the northern (MzLS/BASS) imaging.
   * Slight flux shifts to reconcile the northern and southern (DECaLS) imaging.
   * Initial functionality for different North/South selections.
* Some reformatting of output target files and bits [`PR #294`_]:
   * Introducing a ``NO_TARGET`` bit.
   * Renaming the ``BADSKY`` bit ``BAD_SKY`` for consistency with other bits.
   * Including ``FRACDEV`` and ``FRACDEV_IVAR`` as outputs.

.. _`PR #289`: https://github.com/desihub/desitarget/pull/289
.. _`PR #290`: https://github.com/desihub/desitarget/pull/290
.. _`PR #291`: https://github.com/desihub/desitarget/pull/291
.. _`PR #294`: https://github.com/desihub/desitarget/pull/294

0.19.1 (2018-03-01)
-------------------

* Fix bug whereby FLUX and WAVE weren't being written to truth.fits files
  [`PR #287`_].
* Include OBSCONDITIONS in mock sky/stdstar files for fiberassign [`PR #288`_].

.. _`PR #287`: https://github.com/desihub/desitarget/pull/287
.. _`PR #288`: https://github.com/desihub/desitarget/pull/288

0.19.0 (2018-02-27)
-------------------

This release includes significant non-backwards compatible changes
to importing target mask bits and how mock spectra are generated.

* Major refactor of select_mock_targets code infrastructure [`PR #264`_].
* Restructure desi_mask, bgs_mask, etc. imports to fix readthedocs build
  [`PR #282`_].
* Update RELEASE dictionary with 6000 (northern) for DR6 [`PR #281`_].

.. _`PR #264`: https://github.com/desihub/desitarget/pull/264
.. _`PR #282`: https://github.com/desihub/desitarget/pull/282
.. _`PR #281`: https://github.com/desihub/desitarget/pull/281

0.18.1 (2018-02-23)
-------------------

* Open BGS hdf5 mocks read-only to fix parallelism bug [`PR #278`_].

.. _`PR #278`: https://github.com/desihub/desitarget/pull/278

0.18.0 (2018-02-23)
-------------------

* New target density fluctuations model based on DR5 healpixel info [`PR
  #254`_].
* Include (initial) mock QA plots on targeting QA page [`PR #262`_]
* Added `select_gfa` script [`PR #275`_]
* Update masking for ellipses ("galaxies") in addition to circles
  ("stars") [`PR #277`_].

.. _`PR #254`: https://github.com/desihub/desitarget/pull/254
.. _`PR #262`: https://github.com/desihub/desitarget/pull/262
.. _`PR #275`: https://github.com/desihub/desitarget/pull/275
.. _`PR #277`: https://github.com/desihub/desitarget/pull/277

0.17.1 (2017-12-20)
-------------------

* HPXNSIDE and HPXPIXEL as header keywords for mocks too [`PR #246`_].

.. _`PR #246`: https://github.com/desihub/desitarget/pull/246

0.17.0 (2017-12-20)
-------------------

* Support LyA skewers v2.x format [`PR #244`_].
* Split LRGs into PASS1/PASS2 separate bits [`PR #245`_].
* Sky locations infrastructure [`PR #248`_].
* Mock targets densities fixes [`PR #241`_ and `PR #242`_].

.. _`PR #244`: https://github.com/desihub/desitarget/pull/244
.. _`PR #245`: https://github.com/desihub/desitarget/pull/245
.. _`PR #248`: https://github.com/desihub/desitarget/pull/248
.. _`PR #241`: https://github.com/desihub/desitarget/pull/241
.. _`PR #242`: https://github.com/desihub/desitarget/pull/242

0.16.2 (2017-11-16)
-------------------

* Allows different star-galaxy separations for quasar targets for
  different release numbers [`PR #239`_].

.. _`PR #239`: https://github.com/desihub/desitarget/pull/239

0.16.1 (2017-11-09)
-------------------

* fixes to allow QA to work with mock data [`PR #235`_].
* cleanup of mpi_select_mock_targets [`PR #235`_].
* adds BGS properties notebook documentation [`PR #236`_].

.. _`PR #235`: https://github.com/desihub/desitarget/pull/235
.. _`PR #236`: https://github.com/desihub/desitarget/pull/236

0.16.0 (2017-11-01)
-------------------

* General clean-up prior to running DR5 targets [`PR #229`_].
   * Use :mod:`desiutil.log` instead of verbose (everywhere except mocks)
   * Change ``HEALPix`` references to header keywords instead of dependencies
   * Include ``SUBPRIORITY`` and shape parameter ``IVARs`` in target outputs
* Include GMM model data for mocks when installing [`PR #222`_].
* Initial simplistic code for generating sky positions [`PR #220`_]

.. _`PR #220`: https://github.com/desihub/desitarget/pull/220
.. _`PR #222`: https://github.com/desihub/desitarget/pull/222
.. _`PR #229`: https://github.com/desihub/desitarget/pull/229

0.15.0 (2017-09-29)
-------------------

* Refactored :mod:`desitarget.QA` to calculate density fluctuations in HEALPixels
  instead of in bricks [`PR #217`_]:
* Updated :mod:`desitarget.io` for the DR5 RELEASE number [`PR #214`_]:
* Updated :mod:`desitarget.QA` to produce QA plots [`PR #210`_]:
   * Has a simple binary that runs the plot-making software in full
   * Creates (weighted) 1-D and 2-D density plots
   * Makes color-color plots
   * Produces a simple .html page that wraps the plots, e.g.
     http://portal.nersc.gov/project/desi/users/adamyers/desitargetQA/
* Changes for mocks [`PR #200`_]:
   * Fix isLRG vs. isLRG_colors
   * Correct random seeds when processing pix in parallel
   * Misc other small bug fixes
* Added ``mpi_select_mock_targets``
* Changes for mocks [`PR #228`]:
   * Refactor of ``targets_truth_no_spectra``
   * Solves bug of healpix patterns present in target mocks.
   * Removes current implementation for target fluctuations.
* Added ``desitarget.mock.sky.random_sky`` [`PR #219`_]

.. _`PR #200`: https://github.com/desihub/desitarget/pull/200
.. _`PR #210`: https://github.com/desihub/desitarget/pull/210
.. _`PR #214`: https://github.com/desihub/desitarget/pull/214
.. _`PR #228`: https://github.com/desihub/desitarget/pull/228
.. _`PR #219`: https://github.com/desihub/desitarget/pull/219
.. _`PR #217`: https://github.com/desihub/desitarget/pull/217

0.14.0 (2017-07-10)
-------------------

* Significant update to handle transition from pre-DR4 to post-DR4 data model [`PR #189`_]:
   * :mod:`desitarget.io` can now read old DR3-style and new DR4-style tractor and sweeps files
   * :mod:`desitarget.cuts` now always uses DR4-style column names and formats
   * new 60-bit ``TARGETID`` schema that incorporates ``RELEASE`` column from imaging surveys
   * :mod:`desitarget.brightstar` builds masks on DR4-style data, uses ``RELEASE`` to set DR
   * HEALPix pixel number (current nside=64) added to output target files
   * ``select_targets`` passes around information related to ``HEALPix``
   * column ``PHOTSYS`` added to output files, recording North or South for the photometric system
   * unit tests that explicitly used columns and formats from the data model have been updated

.. _`PR #189`: https://github.com/desihub/desitarget/pull/189

0.13.0 (2017-06-15)
-------------------

* Fix bug when no Lya QSOs are on a brick [`PR #191`_].
* Additional QA plots for mock target catalogs [`PR #190`_]
* Additional debugging and support for healpix input to ``select_mock_targets`` [`PR #186`_].
* Set specific DONE, OBS, and DONOTOBSERVE priorities [`PR #184`_].

.. _`PR #184`: https://github.com/desihub/desitarget/pull/184
.. _`PR #186`: https://github.com/desihub/desitarget/pull/186
.. _`PR #190`: https://github.com/desihub/desitarget/pull/190
.. _`PR #191`: https://github.com/desihub/desitarget/pull/191

0.12.0 (2017-06-05)
-------------------

* Changed refs to ``desispec.brick`` to its new location at :mod:`desiutil.brick` [`PR #182`_].
* Fix ELG and stdstar mock densities; add mock QA [`PR #181`_].
* Updated LRG cuts significantly to match proposed shift in LRG target density [`PR #179`_].
* Major expansion of bright object masking functionality (for circular masks) [`PR #176`_]:
   * Generate SAFE/BADSKY locations around mask perimeters
   * Set the target bits (including TARGETID) for SAFE/BADSKY sky locations
   * Set a NEAR_RADIUS warning for objects close to (but not in) a mask
   * Plot more realistic mask shapes by using ellipses
* Significant expansion of the mocks-to-targets code [`PR #173`_ and `PR #177`_]:
   * Better and more graceful error handling.
   * Now includes contaminants.
   * Much better memory usage.
   * Updated QA notebook.
* Add Random Forest selection for ELG in the sandbox [`PR #174`_].
* Fix ELG and stdstar mock densities; add mock QA [`PR #181`_].

.. _`PR #173`: https://github.com/desihub/desitarget/pull/173
.. _`PR #174`: https://github.com/desihub/desitarget/pull/174
.. _`PR #176`: https://github.com/desihub/desitarget/pull/176
.. _`PR #177`: https://github.com/desihub/desitarget/pull/177
.. _`PR #179`: https://github.com/desihub/desitarget/pull/179
.. _`PR #181`: https://github.com/desihub/desitarget/pull/181
.. _`PR #182`: https://github.com/desihub/desitarget/pull/182

0.11.0 (2017-04-14)
-------------------

* New cuts for standards [`PR #167`_]
* Ensured objtype was being passed to :func:`~desitarget.cuts.isFSTD`.
* Added mock -> targets+spectra infrastructure

.. _`PR #167`: https://github.com/desihub/desitarget/pull/167

0.10.0 (2017-03-27)
-------------------

* Update Travis configuration to catch documentation errors.
* WIP: refactor of mock.build
* added mock.spectra module to connect mock targets with spectra
* fix overflow in LRG sandbox cuts [`PR #160`_]
* fixed many documentation syntax errors

.. _`PR #160`: https://github.com/desihub/desitarget/pull/160

0.9.0 (2017-03-03)
------------------

* Include mapping from MOCKID -> TARGETID.
* Added shapes to gaussian mixture model of target params [`PR #150`_].
* Added basic bright star masking.
* Updates for mock targets.
* Added :mod:`desitarget.sandbox.cuts` area for experimental work.
* Add ELG XD and new LRG to sandbox.

.. _`PR #150`: https://github.com/desihub/desitarget/pull/150

0.8.2 (2016-12-03)
------------------

* Updates for mocks integrated with quicksurvey.

0.8.1 (2016-11-23)
------------------

* Fix :func:`~desitarget.cuts.select_targets` and :func:`~desitarget.gitversion` for Python 3.

0.8.0 (2016-11-23)
------------------

* Adds DESI_TARGET bits for bright object masking.
* MTL sets priority=-1 for any target with IN_BRIGHT_OBJECT set.
* Many updates for reading and manipulating mock targets.
* Adds BGS_FAINT target selection.

0.7.0 (2016-10-12)
------------------

* Added functionality for Random Forest into quasar selection.
* Updates to be compatible with Python 3.5.
* Refactor of merged target list (mtl) code.
* Update template module file to DESI+Anaconda standard.

0.6.1 (2016-08-18
------------------

* `PR #59`_: fix LRG selection (z < 20.46 not 22.46).

.. _`PR #59`: https://github.com/desihub/desitarget/pull/59

0.6.0 (2016-08-17)
------------------

* Big upgrade for how Tractor Catalogues are loaded to DB. Only the mapping
  between Catalogue and DB naming is hardcoded. Compatible DR2.
* Python parallelism. Can choose mulprocessing OR mpi4py.
* Unit test script that compares random rows from random Catalogues with
  what is in the DB.

0.5.0 (2016-08-16)
------------------

* Added obscondition and truesubtype to mocks (`PR #55`_; JFR).
* refactored cut functions to take all fluxes so that they have same call
  signature (`PR #56`_; JM).
* Move data into Python package to aid pip installs (`PR #47`_; BAW).
* Support for Travis, Coveralls and ReadTheDocs (BAW).

.. _`PR #47`: https://github.com/desihub/desitarget/pull/47
.. _`PR #55`: https://github.com/desihub/desitarget/pull/55
.. _`PR #56`: https://github.com/desihub/desitarget/pull/56

0.4.0 (2016-07-12)
------------------

* Updated code from DECaLS DR1 to load DR2 tractor catalaogues to psql db.
* Basic unit test script for checking that db rows match tractor catalogues.

0.3.3 (2016-03-08)
------------------

* Added :func:`~desitarget.cuts.isMWSSTAR_colors`.
* Allow user to specify columns when reading tractor files.
* New code for generating merged target list (MTL).
* Removed unused npyquery code.

0.3.2 (2016-02-15)
------------------

* Add this changes.rst; fix _version.py.

0.3.1 (2016-02-14)
------------------

* `PR #30`_: isolated :mod:`desitarget.io` imports in :mod:`desitarget.cuts`.
* _version.py is wrong in this tag.

.. _`PR #30`: https://github.com/desihub/desitarget/pull/30

0.3 (2016-02-14)
----------------

* `PR #29`_ and `PR #27`_ refactor :mod:`desitarget.cuts` to include per-class
  functions.
* Other changes in git log before (this changes.rst didn't exist yet).
* _version.py is wrong in this tag.

.. _`PR #29`: https://github.com/desihub/desitarget/pull/29
.. _`PR #27`: https://github.com/desihub/desitarget/pull/27

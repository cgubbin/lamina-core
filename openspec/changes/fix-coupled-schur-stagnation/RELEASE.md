# Core 0.2.7 release candidate

Prepare the accepted Schur-stagnation correction from merged PR47 (main d5d60eedb9c789ee644b97db7dc1b1865b41f975) as patch0.2.7. This release preparation changes only package/lock metadata, the changelog heading and documentation of the ordinary Rust IEEE precondition. Numerical operators and acceptance tolerances are unchanged from accepted main.

Local release-test library qualification:1623passed,0failed,1pre-existing ignored. Existing source/archive/compiler and publisher-provenance gates remain required on the exact release revision. Publication belongs to the coordinated consumer-fix release: do not tag this candidate prematurely while dependent mode/Python and Green work remains unqualified or unreviewed.

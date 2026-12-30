// The two NTT loop signatures are the expensive device instantiations. Each loop
// source takes one group of four so builds can schedule the groups independently.
// Other signatures include this list once and still get all twelve slots.
#if !defined(HP_SHARK_FIRST_SLOT) || HP_SHARK_FIRST_SLOT == 1
ExplicitlyInstantiate(HP_SHARK_FAMILY::P1);
ExplicitlyInstantiate(HP_SHARK_FAMILY::P2);
ExplicitlyInstantiate(HP_SHARK_FAMILY::P3);
ExplicitlyInstantiate(HP_SHARK_FAMILY::P4);
#endif
#if !defined(HP_SHARK_FIRST_SLOT) || HP_SHARK_FIRST_SLOT == 5
ExplicitlyInstantiate(HP_SHARK_FAMILY::P5);
ExplicitlyInstantiate(HP_SHARK_FAMILY::P6);
ExplicitlyInstantiate(HP_SHARK_FAMILY::P7);
ExplicitlyInstantiate(HP_SHARK_FAMILY::P8);
#endif
#if !defined(HP_SHARK_FIRST_SLOT) || HP_SHARK_FIRST_SLOT == 9
ExplicitlyInstantiate(HP_SHARK_FAMILY::P9);
ExplicitlyInstantiate(HP_SHARK_FAMILY::P10);
ExplicitlyInstantiate(HP_SHARK_FAMILY::P11);
ExplicitlyInstantiate(HP_SHARK_FAMILY::P12);
#endif

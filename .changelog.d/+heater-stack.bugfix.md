Si220 and SiN300 now put the heater on the top cladding and the pad on the heater,
closing a 70 nm gap in the 3D stack. The GDS masks are unchanged.

**Breaking change for explicit heights.** `zmin_metal` now specifies the pad
bottom directly. To reproduce a previous override, add `thickness_metal`
(0.22 µm by default) to the old value.

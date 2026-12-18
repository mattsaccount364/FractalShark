module

/-! Small raw AT fixtures for StudyAT. The inputs are the AT section of
WriteMetadata from LAAccuracy_TransformOrder28 and LAAccuracy_ProjectedRows.
The View 28 table is a reconstruction, not a dump of a device allocation.
For each component the last two integers are the original binary32 words
widened exactly to binary64 for serialization. Each shared exponent is
decoded as signed int64. No rounded decimal mantissas are used. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.ATCases

structure Component where
  source : Nat
  high : Nat
  low : Nat
  deriving BEq, DecidableEq, Inhabited

structure Field where
  key : String
  exponent : Int
  parts : Array Component
  deriving BEq, Inhabited

def view28 : Array Field := #[
  ⟨"ThresholdC", -119, #[⟨0x3feac46123da9dab, 0x3feac46120000000, 0x3e3ed4ed60000000⟩]⟩,
  ⟨"SqrEscapeRadius", 32, #[⟨0x3ff0000000000000, 0x3ff0000000000000, 0x0⟩]⟩,
  ⟨"RefC", -1, #[⟨0xbff0e441d5e1da47, 0xbff0e441e0000000, 0x3e643c4b80000000⟩,
    ⟨0x3ff569f8b0aa8aa8, 0x3ff569f8c0000000, 0xbe6eaaeac0000000⟩]⟩,
  ⟨"ZCoeff", 75, #[⟨0xbff1df2daf684124, 0xbff1df2da0000000, 0xbe6ed08240000000⟩,
    ⟨0xbfdefa852144824b, 0xbfdefa8520000000, 0xbe144824c0000000⟩]⟩,
  ⟨"CCoeff", 151, #[⟨0x3ff320c19a6879b5, 0x3ff320c1a0000000, 0xbe565e1920000000⟩,
    ⟨0x3ff008879fcb6196, 0x3ff00887a0000000, 0xbe0a4f3500000000⟩]⟩,
  ⟨"InvZCoeff", -76, #[⟨0xbff81e846ac44395, 0xbff81e8460000000, 0xbe65888720000000⟩,
    ⟨0x3fe4e763f5fb51db, 0x3fe4e76400000000, 0xbe54095c40000000⟩]⟩,
  ⟨"CCoeffSqrInvZCoeff", 227, #[⟨0xbff1a5ab23289966, 0xbff1a5ab20000000, 0xbe4944cb40000000⟩,
    ⟨0xbffaac586ab1bd1f, 0xbffaac5860000000, 0xbe65637a40000000⟩]⟩,
  ⟨"CCoeffInvZCoeff", 76, #[⟨0xbff3a77146854567, 0xbff3a77140000000, 0xbe5a1515a0000000⟩,
    ⟨0xbfd7592dd1c9b953, 0xbfd7592de0000000, 0x3e4c6c8d60000000⟩]⟩,
  ⟨"CCoeffNormSqr", 303, #[⟨0x3ff3779154fe4998, 0x3ff3779160000000, 0xbe66036cc0000000⟩]⟩,
  ⟨"RefCNormSqr", -1, #[⟨0x3ff73f1358050a76, 0x3ff73f1360000000, 0xbe5febd620000000⟩]⟩,
  ⟨"factor", 32, #[⟨0x3ff0000000000000, 0x3ff0000000000000, 0x0⟩]⟩]

def canonical : Array Field := #[
  ⟨"ThresholdC", -21614, #[⟨0x3fe009ebc7aef500, 0x3fe009ebc0000000, 0x3e4ebbd400000000⟩]⟩,
  ⟨"SqrEscapeRadius", 32, #[⟨0x3ff0000000000000, 0x3ff0000000000000, 0x0⟩]⟩,
  ⟨"RefC", -3, #[⟨0xbffb7fafc40897ce, 0xbffb7fafc0000000, 0xbe50225f40000000⟩,
    ⟨0x3fcac741409cd9c3, 0x3fcac74140000000, 0x3df39b3860000000⟩]⟩,
  ⟨"ZCoeff", 10823, #[⟨0x3ff878f41794c89e, 0x3ff878f420000000, 0xbe60d66ec0000000⟩,
    ⟨0xbfa7252700539fc0, 0xbfa7252700000000, 0xbdc4e7f000000000⟩]⟩,
  ⟨"CCoeff", 21646, #[⟨0x3fffec34b6ac22fe, 0x3fffec34c0000000, 0xbe62a7ba00000000⟩,
    ⟨0xbfe84d77d90086cc, 0xbfe84d77e0000000, 0x3e4bfde4c0000000⟩]⟩,
  ⟨"InvZCoeff", -10824, #[⟨0x3ff4e738751d10f9, 0x3ff4e73880000000, 0xbe65c5de00000000⟩,
    ⟨0x3fa3c4fa9459ad73, 0x3fa3c4faa0000000, 0xbe174ca520000000⟩]⟩,
  ⟨"CCoeffSqrInvZCoeff", 32470, #[⟨0x3ff2419a2f44fc8c, 0x3ff2419a20000000, 0x3e6e89f920000000⟩,
    ⟨0xbfee9f39a42bb0a2, 0xbfee9f39a0000000, 0xbe40aec280000000⟩]⟩,
  ⟨"CCoeffInvZCoeff", 10823, #[⟨0x3ff51658c0b65083, 0x3ff51658c0000000, 0x3e26ca1060000000⟩,
    ⟨0xbfdd48f2017de02e, 0xbfdd48f200000000, 0xbe17de02e0000000⟩]⟩,
  ⟨"CCoeffNormSqr", 43294, #[⟨0x3ff23ad8bfe62157, 0x3ff23ad8c0000000, 0xbdf9dea900000000⟩]⟩,
  ⟨"RefCNormSqr", -5, #[⟨0x3ff7fb18a4ac4f6e, 0x3ff7fb18a0000000, 0x3e52b13dc0000000⟩]⟩,
  ⟨"factor", 32, #[⟨0x3ff0000000000000, 0x3ff0000000000000, 0x0⟩]⟩]

def nearest : Array Field := #[
  ⟨"ThresholdC", -21614, #[⟨0x3fe009ebc7ada320, 0x3fe009ebc0000000, 0x3e4eb68c80000000⟩]⟩,
  ⟨"SqrEscapeRadius", 32, #[⟨0x3ff0000000000000, 0x3ff0000000000000, 0x0⟩]⟩,
  ⟨"RefC", -3, #[⟨0xbffb7fafc409b8ab, 0xbffb7fafc0000000, 0xbe5026e2a0000000⟩,
    ⟨0x3fcac741409dca86, 0x3fcac74140000000, 0x3df3b950c0000000⟩]⟩,
  ⟨"ZCoeff", 10823, #[⟨0x3ff878f41795c947, 0x3ff878f420000000, 0xbe60d46d80000000⟩,
    ⟨0xbfa7252700540430, 0xbfa7252700000000, 0xbdc5010c00000000⟩]⟩,
  ⟨"CCoeff", 21646, #[⟨0x3fffec34b6aec37b, 0x3fffec34c0000000, 0xbe62a27900000000⟩,
    ⟨0xbfe84d77d9027137, 0xbfe84d77e0000000, 0x3e4bf63b20000000⟩]⟩,
  ⟨"InvZCoeff", -10824, #[⟨0x3ff4e738751c35f8, 0x3ff4e73880000000, 0xbe65c79400000000⟩,
    ⟨0x3fa3c4fa945864c6, 0x3fa3c4faa0000000, 0xbe174f3680000000⟩]⟩,
  ⟨"CCoeffSqrInvZCoeff", 32470, #[⟨0x3ff2419a2f474082, 0x3ff2419a20000000, 0x3e6e8e8100000000⟩,
    ⟨0xbfee9f39a42f640d, 0xbfee9f39a0000000, 0xbe40bd9040000000⟩]⟩,
  ⟨"CCoeffInvZCoeff", 10823, #[⟨0x3ff51658c0b72e29, 0x3ff51658c0000000, 0x3e26e5c520000000⟩,
    ⟨0xbfdd48f2017f094b, 0xbfdd48f200000000, 0xbe17f094c0000000⟩]⟩,
  ⟨"CCoeffNormSqr", 43294, #[⟨0x3ff23ad8bfe91d51, 0x3ff23ad8c0000000, 0xbdf6e2af00000000⟩]⟩,
  ⟨"RefCNormSqr", -5, #[⟨0x3ff7fb18a4ae4631, 0x3ff7fb18a0000000, 0x3e52b918c0000000⟩]⟩,
  ⟨"factor", 32, #[⟨0x3ff0000000000000, 0x3ff0000000000000, 0x0⟩]⟩]

def window : Array Field := #[
  ⟨"ThresholdC", -21614, #[⟨0x3fe009ebc7ada33f, 0x3fe009ebc0000000, 0x3e4eb68d00000000⟩]⟩,
  ⟨"SqrEscapeRadius", 32, #[⟨0x3ff0000000000000, 0x3ff0000000000000, 0x0⟩]⟩,
  ⟨"RefC", -3, #[⟨0xbffb7fafc409b8ab, 0xbffb7fafc0000000, 0xbe5026e2a0000000⟩,
    ⟨0x3fcac741409dcd2b, 0x3fcac74140000000, 0x3df3b9a560000000⟩]⟩,
  ⟨"ZCoeff", 10823, #[⟨0x3ff878f41795c94d, 0x3ff878f420000000, 0xbe60d46d60000000⟩,
    ⟨0xbfa7252700540d80, 0xbfa7252700000000, 0xbdc5036000000000⟩]⟩,
  ⟨"CCoeff", 21646, #[⟨0x3fffec34b6aec33e, 0x3fffec34c0000000, 0xbe62a27980000000⟩,
    ⟨0xbfe84d77d90272be, 0xbfe84d77e0000000, 0x3e4bf63500000000⟩]⟩,
  ⟨"InvZCoeff", -10824, #[⟨0x3ff4e738751c35ee, 0x3ff4e73880000000, 0xbe65c79420000000⟩,
    ⟨0x3fa3c4fa94586cad, 0x3fa3c4faa0000000, 0xbe174f26a0000000⟩]⟩,
  ⟨"CCoeffSqrInvZCoeff", 32470, #[⟨0x3ff2419a2f473fff, 0x3ff2419a20000000, 0x3e6e8e8000000000⟩,
    ⟨0xbfee9f39a42f655d, 0xbfee9f39a0000000, 0xbe40bd9580000000⟩]⟩,
  ⟨"CCoeffInvZCoeff", 10823, #[⟨0x3ff51658c0b72e13, 0x3ff51658c0000000, 0x3e26e5c260000000⟩,
    ⟨0xbfdd48f2017f0a42, 0xbfdd48f200000000, 0xbe17f0a420000000⟩]⟩,
  ⟨"CCoeffNormSqr", 43294, #[⟨0x3ff23ad8bfe91d5e, 0x3ff23ad8c0000000, 0xbdf6e2a200000000⟩]⟩,
  ⟨"RefCNormSqr", -5, #[⟨0x3ff7fb18a4ae4642, 0x3ff7fb18a0000000, 0x3e52b91900000000⟩]⟩,
  ⟨"factor", 32, #[⟨0x3ff0000000000000, 0x3ff0000000000000, 0x0⟩]⟩]

-- The canonical and explicit toward-zero variants have identical AT
-- metadata, although both source file pairs are checked in --audit.
def captures : Array (String × Nat × Array Field) := #[
  ("order28",16045,view28), ("canonical",116694,canonical),
  ("truncate",116694,canonical), ("nearest",116694,nearest), ("window",116694,window)]

-- Each integer has exactly width significant bits. The physical value
-- is significand * 2^shift. Retain trailing zero bits to identify the
-- actual rounding cell. The two original disk runs agree at every width.
structure Cell where
  width : Nat
  key : String
  re : Int
  reShift : Int
  im : Int
  imShift : Int
  deriving Inhabited

def controls : Array Cell := #[
  ⟨48, "RefC", -148580344991650, -48,
    188359104615760, -48⟩,
  ⟨48, "CCoeff", 168251264026002, 104,
    141030569434259, 104⟩,
  ⟨48, "InvZCoeff", -212154797400314, -123,
    183872376527266, -124⟩,
  ⟨53, "RefC", -4754571039732784, -53,
    6027491347704336, -53⟩,
  ⟨53, "CCoeff", 5384040448832073, 99,
    4512978221896302, 99⟩,
  ⟨53, "InvZCoeff", -6788953516810048, -128,
    5883916048872511, -129⟩,
  ⟨64, "RefC", -9737361489372742436, -64,
    12344302280098479860, -64⟩,
  ⟨64, "CCoeff", 11026514839208085394, 88,
    9242579398443625941, 88⟩,
  ⟨64, "InvZCoeff", -13903776802426979277, -139,
    12050260068090903125, -140⟩,
  ⟨80, "RefC", -638147722567532048316099, -80,
    808996194228533976072305, -80⟩,
  ⟨80, "CCoeff", 722633676502341084407895, 72,
    605721683456401469686939, 72⟩,
  ⟨80, "InvZCoeff", -911197916523854513927916, -155,
    789725843822405427218098, -156⟩,
  ⟨96, "RefC", -41821649146185780318443871988, -96,
    53018374584961202655874554385, -96⟩,
  ⟨96, "CCoeff", 47358520623257425307755833777, 56,
    39696576246998726717403265451, 56⟩,
  ⟨96, "InvZCoeff", -59716266657307329424779912466, -171,
    51755472900745162078165250721, -172⟩]

end FractalSharkProofs.ReferenceOrbit.ATCases

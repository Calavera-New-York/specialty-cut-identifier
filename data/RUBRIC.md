# Labelling rubric: specialty-cut diamonds

**First look at `data/anchors/anchors.jpg`.** It shows the recurring cut families
with the exact label each one gets. When a cell matches an anchor, use that label.

Each numbered cell on a sheet is the catalogue photo of one diamond whose shape
the feed only calls "other". Say what the stone's **outline** depicts.

Answer every cell with `category/label`.

## Categories (closed list: use exactly one)

| category | when | label |
|---|---|---|
| `letter` | a letter of an alphabet | `a` … `z` (lower case). Other scripts: the letter's name, e.g. `om`, `alef` |
| `number` | a digit | `0` … `9` |
| `symbol` | a sign or emblem that is not a living thing or an everyday object | `dollar`, `bitcoin`, `euro`, `cross`, `star` (5 points), `hexagram` (6 points, star of David), `quatrefoil` (any four-petal or four-lobe outline: round lobes, pointed petals, or a square with a notch in each side), `trefoil` (three lobes or three pointed petals around a triangle), `club` (three lobes and a stem), `crescent`, `lightning`, `infinity`, `peace`, `arrow`, `spade`, `club`, `yin_yang`, `hamsa`, `logo_<brand>` … |
| `animal` | a real animal or part of one | `butterfly`, `horse_head`, `horse`, `cat`, `cat_head`, `big_cat` (leaping panther/jaguar), `leopard_head`, `dog`, `bull_head`, `bear`, `bird`, `eagle`, `fish`, `dolphin`, `seahorse`, `bat`, `turtle`, `elephant`, `rabbit`, `snake`, `dragon` … |
| `character` | a person, a fictional or cartoon character, a face, a figure, a spirit | `ghost`, `skull`, `alien`, `angel`, `buddha`, `teddy_bear`, `bat_emblem` (the superhero bat logo), `mouse_ears`, or the character's or person's own name in snake_case when you recognise it (`pikachu`, `hello_kitty`, `mickey_mouse`, `donald_trump`, …); otherwise `person`, `face`, `figure` |
| `plant` | flowers, leaves, trees, fruit | `flower` (five or more petals), `leaf` (also the step cut with two opposite corners rounded; see anchors), `maple_leaf`, `tree`, `christmas_tree`, `apple`, `rose`, `tulip`, `lotus`, `cannabis_leaf` … |
| `object` | a man-made or inanimate thing | `crown`, `key`, `coffin` (tapered six-sided, flat top **and** flat bottom), `ring` (any stone with a hole through it or hollow frame, including an O), `cloud`, `car`, `plane`, `guitar`, `house`, `bottle`, `bell`, `anchor`, `sword`, `gun`, `shoe`, `hat`, `boat`, `rocket`, `flame` (round body with pointed tongues), `castle` (towers, temples), `map`, `bone`, `ice_cream`, `drop`, `umbrella`, `chess_piece`, `tooth`, `lips` is anatomy not object … |
| `anatomy` | a human body part | `penis`, `lips`, `hand`, `foot`, `eye`, `breasts`, `buttocks`, `middle_finger`, `tooth`, `heart_organ` … |
| `geometric` | a plain non-figurative outline that is **not** one of the ten standard shapes below | `half_moon` (one straight side, one curved or faceted arc), `shield`, `kite`, `hexagon`, `long_hexagon`, `octagon`, `long_octagon`, `pentagon`, `triangle`, `trapezoid`, `lozenge` (rhombus/diamond), `bullet`, `rectangle`, `square`, `parallelogram`, `fan`, `barrel`, `pinwheel`, `polygon` (other many-sided) … |
| `standard` | the outline is one of the ten standard catalogue shapes, however unusual the faceting | exactly one of `round`, `oval`, `pear`, `marquise`, `heart`, `cushion`, `emerald`, `radiant`, `princess`, `asscher` |
| `unclear` | you cannot tell what the stone is | `no_stone` (placeholder, box, text only), `multiple` (several **different** stones; a matched pair of the same shape gets that shape's label), `side_view` (only the profile is visible and the outline cannot be judged), `unknown` |

## Rules

1. **Judge the outline (silhouette) of the stone**, not its colour, its facet
   pattern, the background, tweezers or the stand. A step-cut oval is
   `standard/oval`. A round stone with a star facet pattern inside is
   `standard/round`.
2. A stone that carries a picture *on* it (an engraved or printed face on a
   plain outline) is labelled by the picture: an engraved leopard face is
   `animal/leopard_head`.
3. Many photos are taken at an angle, lying down, or rotated. Mentally turn the
   stone upright before deciding. A letter is still that letter when rotated.
4. Flat grey "salt and pepper" slices are judged the same way: by outline.
5. Standard versus geometric: rounded outlines with no straight sides are
   `oval`/`round`/`pear`/`marquise`. An oval or marquise whose outline is
   visibly made of straight segments (clear corners) is still `standard` when
   it reads as that shape at a glance: blunt or rounded ends are `oval`, two
   pointed ends are `marquise`, one pointed end and one round end is `pear`.
   Use `geometric/long_hexagon` and `geometric/long_octagon` only for the
   anchor shapes (long straight parallel sides). A round stone with nine or
   more sides is `standard/round`; with exactly eight, `geometric/octagon`. A rectangle with cut corners is `standard/emerald`
   (or `radiant` when brilliant-faceted; `asscher` when square step-cut;
   `princess` is a square with sharp corners; `cushion` a square/rectangle with
   rounded corners and curved sides).
6. Any four-petal or four-lobe outline is `symbol/quatrefoil`, whether the
   petals are round, pointed, or the stone is a square notched on each side.
   Three lobes is `symbol/trefoil` (`symbol/club` with a stem). Five or more
   petals is `plant/flower`.
7. Prefer a label from the lists above when it fits. When nothing fits, coin a
   short, common, singular snake_case noun (`snowman`, `pineapple`). Never
   leave a cell blank; use `unclear/unknown` only as a last resort.
8. If a figurative reading and a geometric reading are both possible, choose
   the figurative one only when you are confident a buyer would see it too.
9. Heads of animals: name the species only when it is clear (`horse_head`,
   `bull_head`, `leopard_head`); an eared head you cannot place is
   `animal/cat_head`. A domed building with towers is `object/taj_mahal`; a
   robed figure with arms outstretched is `character/christ_the_redeemer`; a
   round head with two round ears is `character/mouse_ears`.
10. Every cell is judged on its own. Neighbouring cells are unrelated stones.
   An empty white cell at the end of the last sheet is answered `-`.

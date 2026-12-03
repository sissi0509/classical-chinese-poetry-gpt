# Best poems per model (blind LLM judges; copy-checked)

Each model's highest-scored poem in each judging round. Score = LLM judge overall (1–10, sense is a hard gate). Model poems must have a regular shape (4 or 8 lines) and **no line found word for word in any of the 500,590 real poems in the data**. Compare scores only within one round: judges and samples change between rounds. The real poem in each round is its top-scored real poem, for comparison. Rounds: [round 5](round5/README.md) · [round 6](round6/README.md) · [round 6b](acrostic_r6g/README.md) · [round 7](round7/README.md).

**Best so far:** ft-v2-60k (v2-60k + a short poem-only fine-tune), 疏花送尽雨初收… (round 6, score 8).

## Rounds 3–3c (late Nov, before prose and fine-tuning; 150 poems per model)

| model | score | poem | judge's reason |
|---|---|---|---|
| v2-deep12 | 7.75 | 萧森绿树倚云齐，酒熟山家日易西。不道好时来客少，隔墙时有鹧鸪啼。 | a mountain inn, the day slipping west, few guests, a partridge calling over the wall |
| v2-deep12 | 7.75 | 一泓凝碧绝纤埃，二月芳菲燕子来。旧日芜城新草色，凭谁说向凤凰台。 | clear pool, swallows, new grass over the ruined city, a wistful ending at 凤凰台 (Phoenix Terrace) |
| v2-60k | 7.75 | 寒松鹤影清，相对忽忘情。矫首人间世，吾心到太清。 | pine, crane and a self-forgetting gaze that rises to transcendence |
| v2-wide512 | 7.5 | 去秋逢中秋，中夜便登楼。夜静蛩争语，江清月自流。霜分天地肃，云翳众星浮。此景一何好，他乡空即愁。 | a mid-autumn night on a tower, closing on homesickness |
| long20k | 6.5 | 山驿溪湾蘸柳津，花含野色眼增新。遥知画舫今逢日，更想归帆月送人。 | readable travel quatrain; 遥知画舫今逢日 slightly odd |
| *real (for comparison)* | 8.75 | 镜奁蚕出千黑蚁，钗梁梅小双青豆。吴娘十四未知愁，罗衣已觉伤春瘐。闲寻女伴过西家，鬬草归来日未斜。睡睫蒙蒙娇欲闭，隔帘微雨压杨花。 | exquisite boudoir piece |

## Round 7 (12-02): prose vs more poems at the same data size (100 free poems per model)

| model | score | poem | judge's reason (summary) |
|---|---|---|---|
| v1-60k | 7.5 | 涧底归梅有几丛，竹轩常与白云同。茅檐午枕寂无语，不记西湖春色中。 | plum trees by a ravine, a bamboo pavilion in white clouds, a silent noon nap, forgetting the spring at West Lake: calm recluse mood |
| v2-60k | 7.25 | 野客魂销蓟北堂，四方分散共凄凉。陵前帘幕秋风里，只有垂杨十尺长。 | friends scattered in sorrow; the last image (curtains in the autumn wind, only tall willows left) carries the feeling |
| v5-60k | 6.75 | 有意西清道，登楼尽处登。林深绝涧壑，泉浅动鱼罾。月色时供佛，鶑声喜候僧。今朝天未晓，清梦九华灯。 | climbing to a temple: deep woods, a shallow spring, moonlight offered to the Buddha, orioles greeting a monk; quiet, though one word repeats |
| *real (for comparison)* | 8.75 | 长安寺里多时住，虽守卑官不苦贫。作活每常嫌费力，移居祗是贵容身。初开井浅偏宜树，渐觉街闲省踏尘。更喜往还相去近，门前减却送书人。 | a petty official moving house, plain and exact, with a witty last line |

**藏头诗 (acrostic poems), judged side by side; best poem ranked 1st in its group:**

| model | score | head · poem | judge's reason (summary) |
|---|---|---|---|
| v1-60k | 7.75 | 风雨归舟 (wind, rain, returning boat) · 风汀橘柚半浮秋，雨碛蒹葭一倚楼。归雁过江天际落，舟行无定水东流。 | an autumn river scene that turns into drifting unease at the end |
| v2-60k | 7.25 | 故园何处 (where is my old home) · 故园麦陇已秋光，园树枝头尚带香。何处茅檐逐墟火，处处砧杵起凄凉。 | an autumn homeland scene that lands on homesickness |
| v5-60k | 6.75 | 万事如意 (may all go well) · 万里浮云志未酬，事功终不到东楼。如今日日供斋钵，意淡如云未到头。 | from unfulfilled ambition to a calm life with an alms bowl; the clouds of the opening come back |

## Round 6 + 6b (12-02): mixed windows and the poem fine-tune (150 free poems per model)

| model | score | poem | judge's reason (summary) |
|---|---|---|---|
| **ft-v2-60k** | **8** | 疏花送尽雨初收，门外红稀燕子稠。客路关山欲分袂，未知何处雨淹留。 | late-spring rain clears, few blossoms and many swallows, then a parting on the road; natural, and the rain comes back in the ending |
| ft-v3-win256 | 7.5 | 独拥寒炉尽夕凉，青灯明灭烧馀香。钟声催雨秋风急，月色疏林冷入堂。 | alone by a cold stove, a flickering lamp, bell, wind and rain, cold moonlight in the hall: one unified mood |
| ft-m1 | 7.25 | 小诗村酒共论文，未许儿曹醉玉盆。禅寂无人共谈道，夜来风雨过柴门。 | poems and village wine, no one to talk Buddhism with, a night storm passing the brushwood gate: quietly lonely |
| ft-m2 | 7.25 | 萧萧篱落动离思，小饮无因不尽卮。行到故园风雨后，独题残帙对寒池。 | thoughts of parting, a drink, home after the rain, writing alone by a cold pond |
| v3-win256 | 7.25 | 雪蕊冰肌不染霜，此生尤爱是山房。吾侪若会应疏散，南北枝梧各异乡。 | plum blossom and a mountain hut, then friends scattering like branches to different lands |
| v4-mix-tags | 7.25 | 鼓棹潮生岛屿昏，近林花事密于门。青山一抹云霏湿，投老风烟锁暮村。 | rowing at dusk, dense blossoms, wet clouds on green hills, mist over the village in old age |
| v2-60k | 7.25 | 铁笛吹霜树，清辉深夜流。寒城遥不闭，不似故园秋。 | an iron flute, frosty trees, a cold city gate left open, unlike autumn at home: compact |
| v4-mix-shared | 7 | 雾塞霜清入楚津，战袍犹带路傍尘。王孙不识秦台客，只记扬州雪与人。 | a dusty soldier reaching the south, remembering the snow of Yangzhou and one person |
| *real (for comparison)* | 10 | 夔府孤城落日斜，每依南斗望京华。听猨实下三声泪，奉使虚随八月查。画省香炉违伏枕，山楼粉堞隐悲笳。请看石上藤萝月，已暎洲前芦荻花。 | Du Fu in exile, longing for the capital; each couplet builds to moonlight on the reeds |

**藏头诗, round 6b (each head's 8 poems judged together); best poem ranked 1st in its group:**

| model | score | head · poem | judge's reason (summary) |
|---|---|---|---|
| ft-v3-win256 | 7.25 | 秋山明月 (autumn hills, bright moon) · 秋水澄清彻底清，山容云影见蓬瀛。明朝郢曲无人和，月满青松何处声。 | clear water and cloud, an old idiom for a song no one can answer, ending on a lonely question |
| ft-v2-60k | 7 | 万事如意 (may all go well) · 万峰深处小瀛洲，事业曾经四十秋。如此溪山无旧侣，意行何处觅神游。 | a mountain retreat after forty years of work, old friends gone; clear with a quiet ending |
| v2-60k | 7 | 秋山明月 · 秋山风露冷飕飗，山籁无端尽自幽。明月独怜湘水阔，月明犹上洞庭头。 | cold wind, mountain sounds, a moon over wide rivers and lakes: one lonely, spacious mood |
| v3-win256 | 7 | 海阔天空 (wide sea, open sky) · 海水烟光远近通，阔波鳞次夕阳红。天南自是云山梦，空使南人谩倚篷。 | misty sea light, waves red at sunset, a quiet longing at the end |
| v4-mix-tags | 7 | 相思无尽 (endless longing) · 相会山阳月渐凉，思君院落于他乡。无端玉树萧疏影，尽是流星度短墙。 | a cooling moon, missing someone far away, meteors over a low wall |
| ft-m1 | 6.75 | 旧梦难寻 (old dreams hard to find) · 旧隠新缄报旧知，梦魂犹自隔江湄。难回白发依江汉，寻觅青山慰我思。 | a letter to an old friend, a river in between, growing old, looking to green hills for comfort |
| v4-mix-shared | 6.75 | 岁岁平安 (peace year after year) · 岁尽生涯难数还，岁华历尽总伤颜。平生却被网罗误，安得双凫白蓼湾。 | years spent in office, longing to escape to a quiet river bay |
| ft-m2 | 6.75 | 万里长城 (the Great Wall) · 万里江山入望赊，里闾风物半渔家。长芦烟隔秦淮水，城郭潮齐吴越花。 | a coherent view of the lower Yangtze: fishing homes, reed mist, tides and flowers |

## Round 5 (12-02): classical prose, v3 shapes (150 free poems per model)

| model | score | poem | judge's reason (summary) |
|---|---|---|---|
| v2-60k | 7.5 | 一条溪水绕层峦，古寺深秋水石寒。最是山门无客过，一枝分赠白云端。 | a stream, an old temple in late autumn, no visitors, a branch given to the white clouds |
| v3-wide512 | 7.25 | 芦叶初肥极浦斜，系人维上小船家。鲈肥吴鲙供新脔，粳熟乡楼奉早瓜。川近作村时有雁，江清入梦合无哗。西风几曲渔歌动，天阔平堤柳色斜。 | a rich riverside village: reeds, perch, rice, geese, fishing songs; one word repeats |
| v3-win256 | 7 | 岗上晨钟响，溪边灯火昏。一痕如带月，犹似过淮村。 | a dawn bell, lamps by a stream, a thin moon recalling a village on the Huai river |
| v2-40k | 6.75 | 春明底事老农家，犹自开堂看晚花。喜见修篁暗山屋，一窗凉雨暗春茶。 | a farmhouse with bamboo and cool rain over spring tea; one word repeats |
| v3-150k | 6.75 | 半入溪阴坐起迟，数声流水送残诗。闲居更欲寻前事，高枕无多逐梦思。 | sitting late by a stream, the water carrying away an unfinished poem: one gentle mood |
| v3-deep12 | 6.75 | 涨浦明如练，孤城暮复西。众山喧鼓角，估客起楼鸡。萧索江帆暗，萧条马驿迷。离情回首处，应傍水门西。 | a river town at dusk: drums, merchants, dim sails, a parting by the water gate; two words repeat |
| long20k | 6.75 | 一峰地僻人间少，十里烟浓鸟下多。还似海头风日好，三家时听竹斋歌。 | a remote peak in thick mist with birds, songs from a few houses |
| v3-60k | 6 | 客去何忙尽，年闲剩有功。惨凉余雨后，上下夕阳中。嘒嘒鸣空碧，纷纷绿暗红。尚余桑落理，啼倦暮年翁。 | dusk after rain, cicadas, fading red, an old man at the end; the opening is forced |
| *real (for comparison)* | 9 | 远岸商歌不忍听，恨随纤草满沙汀。春归王谢空堂燕，风散齐梁废苑萤。紫盖黄旗人寂寞，琼枝璧月事飘零。新亭风景时时异，惟有垂杨似旧青。 | nostalgia for a fallen southern capital; image and feeling merge |

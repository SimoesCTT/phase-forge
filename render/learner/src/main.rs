// Copyright © 2026 Americo Simoes (OLYSSIPO / SimoesCTT). All rights reserved.
// Phase Forge Source-Available Licence 1.0 — see LICENSE / COPYRIGHT.md. Not open source.
//! Phase Forge Render learner — Rust core (2026-12-29).
//! Same maths/state/endpoints/diet as render/app.py (Python), but the
//! learning loop, HTTP server and bookkeeping run in Rust: thousands
//! of learn steps per second on free CPU instead of Python's pace.
//! HTTPS fetching shells out to curl (fallback: python3 urllib) —
//! std-only Rust has no TLS; the hot loop never touches it.
//! Licence-clean diet only. No spending. GitHub is its memory.
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const ALPHABET: &[u8] = b" abcdefghijklmnopqrstuvwxyz0123456789.,;:!?'-()/\n\"_=#*+<>[]{}|&%$@\\`~^";
const NSYM: usize = 70;
const N: usize = 128;
const DIM: usize = 3640; // z+qpair+qborn (=640) + QTRI/QQUAD/QQUINT 3*4*250 sampled raw tuples (shrunk from 1000/order: dim 12640 saturated free-tier CPU, /health timed out)
const TUPLE_M: usize = 250;
/// Deterministic hash uniform in [0,1), identical in bridge/JS/Python.
fn hash_uniform(seed: u32, a: usize, b: usize) -> f64 {
    let mut h: u32 = seed ^ (a as u32).wrapping_mul(0x9E3779B1)
        ^ (b as u32).wrapping_mul(0x85EBCA6B);
    h ^= h >> 15; h = h.wrapping_mul(0x2C1B3C6D);
    h ^= h >> 12; h = h.wrapping_mul(0x297A2D39);
    h ^= h >> 15;
    h as f64 / 4294967296.0
}
fn tuple_index(t: usize, k: usize, ord: usize, n: usize) -> usize {
    let seed = 0x51AB3u32.wrapping_add((ord as u32) * 0x1000193);
    let mut idx = (hash_uniform(seed, t, k) * n as f64) as usize % n;
    for kk in 0..k {
        let raw = (hash_uniform(seed, t, kk) * n as f64) as usize % n;
        if idx == raw { idx = (idx + 1 + k) % n; }
    }
    idx
}
const ALPHA: f64 = 2.0;
const COUPLING: f64 = 0.16;
const LR: f64 = 0.05;
const GC: f64 = 0.73736887808;
const GS: f64 = 0.67549029426;
const REPO: &str = "SimoesCTT/phase-forge";
// Separate state per Render account (2026-12-30): both learners hold
// the same GitHub token and both commit — Render 1 (phase-forge)
// writes render/state.json, Render 2 (phase-forge-v4h3, sudoavenzoar
// account) writes render/state2.json, so they never clobber each
// other. Each reloads only its own file on wake.
fn state_path() -> String {
    let p = env("PF_STATE_PATH", "");
    if !p.is_empty() { return p; }
    let h = env("RENDER_EXTERNAL_HOSTNAME", "");
    if h.contains("v4h3") { "render/state2.json".into() }
    else { "render/state.json".into() }
}
// Diet catalogue (2026-12-30): 600 Project Gutenberg public-domain
// English fiction/drama titles, generated from Gutenberg's own
// pg_catalog.csv: Language=en, fiction/drama subjects, every author
// died <=1930, duplicate editions removed, stride-sampled for variety.
// The original 24 titles are appended last and seeded as already read,
// so learning starts on new material. Held-out benchmark books
// (Northanger Abbey 121, A Tale of Two Cities 98, Oliver Twist 730)
// are deliberately excluded. No-repeat: each brain owns a deterministic
// shard of this catalogue and does not repeat a book until its shard
// is exhausted; read book IDs persist in the GitHub state commit.
const BOOKS: &[(u32, &str)] = &[
    (15,"Moby-Dick; or, The Whale"), (55,"The Wonderful Wizard of Oz"), (108,"The Return of Sherlock Holmes"),
    (128,"The Arabian Nights Entertainments"), (141,"Mansfield Park"), (165,"McTeague: A Story of San Francisco"),
    (208,"Daisy Miller: A Study"), (225,"At the Back of the North Wind"), (286,"Laddie: A True Blue Story"),
    (310,"Before Adam"), (332,"The Burial of the Guns"), (358,"The Scarlet Car"),
    (380,"Weir of Hermiston: An Unfinished Romance"), (420,"Dorothy and the Wizard in Oz"), (432,"The Ambassadors"),
    (459,"The White People"), (484,"Poor and Proud; Or, The Fortunes of Katy Redburn: A Story for Young Folks"), (506,"The Shuttle"),
    (520,"The Life and Adventures of Santa Claus"), (537,"Tales of Terror and Mystery"), (580,"The Pickwick Papers"),
    (638,"An Outcast of the Islands"), (647,"The Dynamiter"), (696,"The Castle of Otranto"),
    (708,"The Princess and the Goblin"), (726,"A Psychological Counter-Current in Recent Fiction"), (773,"Lord Arthur Savile's Crime; The Portrait of Mr. W.H., and Other Stories"),
    (790,"Lady Windermere's Fan"), (821,"Dombey and Son"), (850,"Tom Grogan"),
    (869,"The Soul of Nicholas Snyders; Or, The Miser of Zandam"), (882,"Sketches by Boz, Illustrative of Every-Day Life and Every-Day People"), (903,"The White Company"),
    (928,"Alice's Adventures in Wonderland HTML Edition"), (959,"The Lost Princess of Oz"), (976,"Tanglewood Tales"),
    (1026,"The Diary of a Nobody"), (1044,"Extract from Captain Stormfield's Visit to Heaven"), (1064,"The Masque of the Red Death"),
    (1083,"The Arrow of Gold: A Story Between Two Notes"), (1107,"The Taming of the Shrew"), (1116,"The Merry Wives of Windsor"),
    (1127,"Othello"), (1144,"In the Cage"), (1173,"The Economist"),
    (1195,"Glasses"), (1210,"Kwaidan: Stories and Studies of Strange Things"), (1240,"The Playboy of the Western World: A Comedy in Three Acts"),
    (1289,"Three Ghost Stories"), (1312,"Selected Stories of Bret Harte"), (1352,"An Old Maid"),
    (1374,"Vendetta"), (1394,"The Holly-Tree"), (1413,"Tom Tiddler's Ground"),
    (1424,"Castle Rackrent"), (1433,"The Red Inn"), (1449,"The Valley of the Moon"),
    (1463,"The Private Papers of Henry Ryecroft"), (1476,"Chance: A Tale in Two Parts"), (1489,"The New McGuffey First Reader"),
    (1547,"Sir Thomas More"), (1571,"Critias"), (1596,"Smoke Bellew"),
    (1621,"Miss or Mrs.?"), (1628,"My Lady's Money"), (1649,"Ferragus, Chief of the Dévorants"),
    (1668,"The Tapestried Chamber, and Death of the Laird's Jock"), (1686,"The Secret of the Night"), (1715,"Eugenie Grandet"),
    (1742,"Miss Civilization: A Comedy in One Act"), (1757,"The Cruise of the Dolphin"), (1764,"Billy and the Big Stick"),
    (1812,"A Prince of Bohemia"), (1821,"A Charmed Life"), (1829,"Mae Madden"),
    (1867,"The Diary of a Goose Girl"), (1899,"The Village Rector"), (1917,"The Queen of Hearts"),
    (1941,"Letters of Two Brides"), (1967,"The Brotherhood of Consolation"), (1993,"Told After Supper"),
    (2037,"Novel Notes"), (2079,"From the Memoirs of a Minister of France"), (2129,"Murad the Unlucky, and Other Tales"),
    (2166,"King Solomon's Mines"), (2185,"Maruja"), (2271,"He Fell in Love with His Wife"),
    (2283,"The Lost Road"), (2315,"The Flag-Raising"), (2343,"The Adventure of Wisteria Lodge"),
    (2350,"His last bow"), (2366,"The Beldonald Holbein"), (2400,"Vikram and the Vampire: Classic Hindu Tales of Adventure, Magic, and Romance"),
    (2429,"Lost Face"), (2451,"Caught in the Net"), (2486,"Queer Little Folks"),
    (2508,"Stories in Light and Shadow"), (2524,"My Lady Ludlow"), (2536,"Amphitryon"),
    (2550,"Tales of Trail and Town"), (2574,"On the Frontier"), (2601,"Heartsease; Or, The Brother's Wife"),
    (2648,"George Cruikshank"), (2692,"A Protegee of Jack Hamlin's, and Other Stories"), (2705,"Sally Dows"),
    (2717,"Nona Vincent"), (2727,"Allan's Wife"), (2744,"Mary Stuart Celebrated Crimes"),
    (2750,"Joan of Naples Celebrated Crimes"), (2758,"Marquise De Ganges Celebrated Crimes"), (2777,"Cabbages and Kings"),
    (2795,"Bob, Son of Battle"), (2830,"Reginald"), (2855,"Elissa; Or, The Doom of Zimbabwe"),
    (2865,"Otto of the Silver Hand"), (2992,"The Middle-Class Gentleman"), (3027,"The Orange Fairy Book"),
    (3048,"The Little Duke: Richard the Fearless"), (3090,"Complete Original Short Stories of Guy De Maupassant"), (3105,"That Fortune"),
    (3155,"She"), (3179,"The American Claimant"), (3189,"Sketches New and Old"),
    (3268,"The Mysteries of Udolpho"), (3324,"A Rebellious Heroine"), (3374,"The Entire March Family Trilogy"),
    (3404,"April Hopes"), (3465,"Under Two Flags"), (3499,"Jo's Boys"),
    (3619,"Cousin Maude"), (3655,"The Parent's Assistant; Or, Stories for Children"), (3696,"The Prince and the Page: A Story of the Last Crusade"),
    (3712,"The Chateau of Prince Polignac"), (3719,"The Mistletoe Bough"), (3770,"A Second Book of Operas"),
    (3802,"The Lerouge Case"), (3818,"By Reef and Palm"), (3922,"The Red Lily — Complete"),
    (3953,"Cinq-Mars"), (3995,"Madame Chrysantheme — Complete"), (4032,"Atlantis: The Antedeluvian World"),
    (4070,"The Master Builder"), (4216,"Touch and Go: A Play in Three Acts"), (4246,"Beulah"),
    (4268,"Cousin Phillis"), (4281,"Helen's Babies"), (4299,"The Whirlpool"),
    (4308,"The Town Traveller"), (4347,"My Young Alcides: A Faded Photograph"), (4379,"The Fortunate Youth"),
    (4398,"The Tides of Barnegat"), (4460,"Beauchamp's Career — Complete"), (4492,"Farina"),
    (4516,"Peter: A Novel of Which He is Not the Hero"), (4558,"Barry Lyndon"), (4591,"After a shadow, and other stories"),
    (4599,"The Small House at Allington"), (4617,"Woman's Trials; Or, Tales and Sketches from the Life around Us"), (4625,"Lizzy Glenn; Or, The Trials of a Seamstress"),
    (4631,"The Hand but Not the Heart; Or, The Life-Trials of Jessie Loring"), (4661,"Madame Aubin"), (4680,"Manuel Pereira; Or, The Sovereign Rule of South Carolina"),
    (4707,"The Valley of Silent Men: A Story of the Three River Country"), (4743,"The Country Beyond: A Romance of the Wilderness"), (4763,"The Game of Logic"),
    (4796,"Jack Tier; Or, The Florida Reef"), (4926,"The Age of Chivalry"), (4954,"Laicus; Or, the Experiences of a Layman in a Country Parish."),
    (4989,"A Sweet Girl Graduate"), (5051,"The Morals of Marcus Ordeyne : a Novel"), (5100,"Alaeddin and the Enchanted Lamp"),
    (5141,"What Katy Did at School"), (5169,"Hardscrabble; or, the fall of Chicago: a tale of Indian warfare"), (5227,"Sant' Ilario"),
    (5256,"The History of the Life of the Late Mr. Jonathan Wild the Great"), (5306,"Down the Ravine"), (5339,"Peter Schlemihl"),
    (5435,"The Stillwater Tragedy"), (5589,"The Elixir"), (5618,"Six Plays"),
    (5651,"Dreams and Dream Stories"), (5680,"Heroic Romances of Ireland, Translated into English Prose and Verse — Complete"), (5744,"The Fat and the Thin"),
    (5770,"The Rover Boys in the Jungle; Or, Stirring Adventures in Africa"), (5834,"Bimbi: Stories for Children"), (5871,"Green Fancy"),
    (5898,"Jess"), (5972,"A Fascinating Traitor: An Anglo-Indian Story"), (5990,"Rosamond, or, the Youthful Error: A Tale of Riverside; And Other Stories"),
    (6013,"Viola Gwyn"), (6043,"The Spanish Tragedie"), (6059,"Confession; Or, The Blind Heart. A Domestic Story"),
    (6082,"Our Pilots in the Air"), (6102,"From Jest to Earnest"), (6168,"Fifty Famous People: A Book of Short Stories"),
    (6364,"Warlock o' Glenwarlock: A Homely Romance"), (6376,"Self-Raised; Or, From the Depths"), (6436,"Castle Nowhere"),
    (6455,"The Little Lady of the Big House"), (6490,"The Betrothed"), (6571,"The Queen Pedauque"),
    (6650,"Immensee"), (6680,"The Bores: A Comedy in Three Acts"), (6731,"The Duenna: A Comic Opera"),
    (6757,"Fanny, the Flower-Girl; or, Honesty Rewarded. To Which are Added Other Tales"), (6784,"Love and Intrigue: A Tragedy"), (6801,"Beverly of Graustark"),
    (6850,"Esther : a book for girls"), (6905,"The Boy Aviators in Africa; Or, an Aerial Ivory Trail"), (6936,"Robinson Crusoe — in Words of One Syllable"),
    (7005,"The Antiquary — Complete"), (7062,"A Daughter of Fife"), (7085,"Fanshawe"),
    (7102,"Adventures of Huckleberry Finn, Chapters 11 to 15"), (7114,"Une Vie, a Piece of String and Other Stories"), (7165,"The Legends of Saint Patrick"),
    (7241,"Fables of La Fontaine — a New Edition, with Notes"), (7311,"The Leatherwood God"), (7359,"Indian Summer"),
    (7410,"The Minister's Charge; Or, The Apprenticeship of Lemuel Barker"), (7447,"The Rising of the Court"), (7487,"Count Alarcos; a Tragedy"),
    (7529,"The Reverberator"), (7671,"What Will He Do with It? — Complete"), (7761,"Falkland, Complete"),
    (7823,"The Attaché; or, Sam Slick in England — Complete"), (7835,"Lothair"), (7866,"An Ambitious Man"),
    (7891,"The Dead Alive"), (7929,"Parisians in the Country"), (7986,"Plays by Anton Chekhov, Second Series"),
    (8079,"Pamela Giraud: A Play in Five Acts"), (8128,"In Ghostly Japan"), (8188,"The Mysterious Key and What It Opened"),
    (8374,"Alton Locke, Tailor and Poet: An Autobiography"), (8404,"Jane Talbot"), (8443,"The Mysteries of Montreal: Being Recollections of a Female Physician"),
    (8491,"Chronicle of the Cid"), (8564,"Life and Travels of Mungo Park"), (8604,"The House of Atreus; Being the Agamemnon, the Libation bearers, and the Furies"),
    (8659,"Sabbath in Puritan New England"), (8681,"The Face and the Mask"), (8732,"Through the Fray: A Tale of the Luddite Riots"),
    (8873,"The Isle of Unrest"), (8883,"A Love Story"), (8914,"England, My England"),
    (8944,"The Elect Lady"), (9070,"The Imaginary Invalid"), (9102,"Run to Earth: A Novel"),
    (9176,"Queen Mary; and, Harold"), (9192,"The Channings: A Story"), (9205,"Sights from a Steeple (From \"Twice Told Tales\")"),
    (9211,"The Sister Years (From \"Twice Told Tales\")"), (9218,"Footprints on the Sea-Shore (From \"Twice Told Tales\")"), (9225,"Monsieur du Miroir (From \"Mosses from an Old Manse\")"),
    (9231,"Earth's Holocaust (From \"Mosses from an Old Manse\")"), (9239,"Old News (From: \"The Snow Image and Other Twice-Told Tales\")"), (9258,"The Miraculous Pitcher (From: \"A Wonder-Book for Girls and Boys\")"),
    (9305,"One Day's Courtship, and The Heralds of Fame"), (9329,"The Widow O'Callaghan's Boys"), (9387,"Theresa Marchmont, or, the Maid of Honour: A Tale"),
    (9475,"The Lovels of Arden"), (9499,"The Dream"), (9616,"Ramuntcho"),
    (9763,"Alice, or the Mysteries — Book 01"), (9770,"Alice, or the Mysteries — Book 08"), (9788,"Ned Myers, or, a Life Before the Mast"),
    (9838,"Strong Hearts"), (9968,"The Young Woodsman; Or, Life in the Forests of Canada"), (10009,"Wild Northern Scenes; Or, Sporting Adventures with the Rifle and the Rod"),
    (10087,"Old Lady Number 31"), (10123,"Aunt Jane's Nieces"), (10234,"Old Creole Days: A Story of Creole Life"),
    (10340,"Dab Kinzer: A Story of a Growing Boy"), (10368,"The Vizier of the Two-Horned Alexander"), (10433,"A Flock of Girls and Boys"),
    (10519,"Mercy Philbrick's Choice"), (10606,"Hamlet A Study with the Text of the Folio of 1623"), (10737,"Book about Animals"),
    (10778,"The Prose Marmion: A Tale of the Scottish Border"), (10865,"Play-Making: A Manual of Craftsmanship"), (10926,"Saxe Holm's Stories First Series"),
    (11007,"Jemmy Stubbins, or the Nailer Boy Illustrations of the Law of Kindness"), (11058,"Jack Archer: A Tale of the Crimea"), (11111,"Only an Irish Boy; Or, Andy Burke's Fortunes"),
    (11144,"Somewhere in France"), (11257,"Little Folks Astray"), (11346,"The Saint's Tragedy"),
    (11470,"His big opportunity"), (11603,"The House of Cobwebs and Other Stories"), (11661,"The Piper: A Play in Four Acts"),
    (11723,"Among the Trees at Elmridge"), (11913,"Mr. Meeson's Will"), (12016,"The Merchant of Berlin: An Historical Novel"),
    (12047,"Legends of the Madonna as Represented in the Fine Arts"), (12141,"The Spanish Curate: A Comedy"), (12191,"The Red Axe"),
    (12224,"We Girls: a Home Story"), (12304,"Nancy: A Novel"), (12352,"Iola Leroy; Or, Shadows Uplifted"),
    (12386,"Samantha at the St. Louis Exposition"), (12442,"In the Days of My Youth: A Novel"), (12555,"The tragedy of the Korosko"),
    (12609,"Back to the Woods: The Story of a Fall from Grace"), (12680,"Children of the Ghetto: A Study of a Peculiar People"), (12734,"The Young Engineers in Colorado; Or, At Railroad Building in Earnest"),
    (12793,"Cobwebs from an Empty Skull"), (12850,"A Philological Essay Concerning the Pygmies of the Ancients"), (12952,"Four Boy Hunters; Or, The Outing of the Gun Club"),
    (13032,"The Book of Noodles Stories of Simpletons; or, Fools and Their Follies"), (13191,"The Cross of Berny; Or, Irene's Lovers"), (13276,"The Mission"),
    (13340,"Mr. Isaacs, A Tale of Modern India"), (13438,"A King's Comrade: A Story of Old Hereford"), (13483,"The Drama"),
    (13554,"Aftermath Part second of \"A Kentucky Cardinal\""), (13679,"Andrew the Glad"), (13801,"Harvest"),
    (13879,"The Death of Balder"), (13932,"Whosoever Shall Offend"), (14051,"The End of the World: A Love Story"),
    (14195,"The Haunted and the Haunters; Or, The House and the Brain"), (14246,"Mercadet: A Comedy in Three Acts"), (14368,"Hebraic Literature; Translations from the Talmud, Midrashim and Kabbala"),
    (14414,"Lancashire Idylls (1898)"), (14454,"The Doctor's Dilemma"), (14548,"The Laws of Candy Beaumont & Fletcher's Works (3 of 10)"),
    (14610,"Miss Elliot's Girls: Stories of Beasts, Birds, and Butterflies"), (14654,"A Daughter of the Snows"), (14682,"My Friend Prospero"),
    (14762,"Now or Never; Or, The Adventures of Bobby Bright: A Story for Young Folks"), (14844,"The Taming of Red Butte Western"), (14876,"The Forest Runners: A Story of the Great War Trail in Early Kentucky"),
    (14903,"The Knights of the White Shield Up-the-Ladder Club Series, Round One Play"), (14967,"A Gentleman Vagabond and Some Others"), (15067,"The Cathedral"),
    (15123,"David Lockwin—The People's Idol"), (15183,"The Tragedy of the Chain Pier Everyday Life Library No. 3"), (15247,"John Henry Smith: A humorous romance of outdoor life"),
    (15321,"Tracy Park: A Novel"), (15383,"The Photoplay: A Psychological Study"), (15465,"Parisian Points of View"),
    (15538,"Hetty Gray;"), (15585,"Humorous Masterpieces from American Literature"), (15621,"The Story of Jack and the Giants"),
    (15727,"Gritli's Children"), (15792,"Folk lore"), (15852,"The Texan Star: The Story of a Great Fight for Liberty"),
    (15875,"The Unseen Bridegroom; Or, Wedded For a Week"), (15920,"Outward Bound Or, Young America Afloat: A Story of Travel and Adventure"), (15985,"Deephaven and Selected Stories & Sketches"),
    (16050,"The Gold Hunters' Adventures; Or, Life in Australia"), (16094,"For Woman's Love"), (16129,"In Luck at Last"),
    (16205,"The Physiology of Marriage, Complete"), (16222,"Winter Evening Tales"), (16257,"The Turtles of Tasman"),
    (16310,"Cinderella, and Other Stories"), (16366,"The Workingman's Paradise: An Australian Labour Novel"), (16408,"The Grey Wig: Stories and Novelettes"),
    (16476,"The Rover Boys on Land and Sea: The Crusoes of Seven Islands"), (16608,"Bruvver Jim's Baby"), (16682,"Adrien Leroy"),
    (16861,"The Wedge of Gold"), (16918,"Hills of the Shatemuc"), (17006,"Two Christmas Celebrations"),
    (17084,"Guy Livingstone; or, 'Thorough'"), (17168,"The Queen of the Pirate Isle"), (17200,"Angel Agnes The Heroine of the Yellow Fever Plague in Shreveport"),
    (17349,"Frank among the Rancheros"), (17428,"Pembroke: A Novel"), (17496,"Elsie at Home"),
    (17566,"The Shoulders of Atlas: A Novel"), (17618,"Jethou; or, Crusoe Life in the Channel Isles"), (17669,"The Three Brides, Love in a Cottage, and Other Tales"),
    (17780,"Scenes of Clerical Life"), (17854,"The Sport of the Gods"), (17891,"Evelina's Garden"),
    (17964,"Olympian Nights"), (18057,"Flower of the Dusk"), (18110,"The Bridal March; One Day"),
    (18181,"The Path of Duty, and Other Stories"), (18310,"The Delight Makers"), (18399,"The Shipwreck A Story for the Young"),
    (18459,"Hypnerotomachia: The Strife of Loue in a Dreame"), (18549,"The Von Toodleburgs; Or, The History of a Very Distinguished Family"), (18604,"The Ice-Maiden: and Other Tales."),
    (18674,"A Chinese Wonder Book"), (18701,"Choice Readings for the Home Circle"), (18756,"The Heart's Kingdom"),
    (18810,"Alec Forbes of Howglen"), (18859,"Cross Purposes and The Shadows"), (18896,"Faith Gartney's Girlhood"),
    (18990,"Billy Whiskers' Adventures"), (19025,"A Sweet Little Maid"), (19122,"Love Instigated: The Story of a Carved Ivory Umbrella Handle"),
    (19196,"Homeburg Memories"), (19303,"Raftmates: A Story of the Great River"), (19401,"The Plunderer"),
    (19472,"Branded"), (19593,"The Third Violet"), (19702,"The Rector of St. Mark's"),
    (19754,"Debit and Credit Translated from the German of Gustav Freytag"), (19802,"Cobwebs and Cables"), (19896,"Queer Stories for Boys and Girls"),
    (19981,"Doctor Luke of the Labrador"), (20031,"A Final Reckoning: A Tale of Bush Life in Australia"), (20081,"A Houseful of Girls"),
    (20180,"Mr. Kris Kringle: A Christmas Tale"), (20257,"A Political Romance"), (20323,"That Stick"),
    (20399,"Kate Carnegie and Those Ministers"), (20438,"Moriah's Mourning and Other Half-Hour Sketches"), (20524,"Culm Rock The Story of a Year: What it Brought and What it Taught"),
    (20561,"Little Ferns For Fanny's Little Friends"), (20693,"The Jungle Baby"), (20741,"The Adventures of a Dog, and a Good Dog Too"),
    (20789,"The Grammar School Boys Snowbound; or, Dick & Co. at Winter Sports"), (20868,"Cat and Dog; Or, Memoirs of Puss and the Captain"), (20984,"Prudy Keeping House"),
    (21042,"Roger Ingleton, Minor"), (21060,"The Congo Rovers: A Story of the Slave Squadron"), (21071,"The Rover's Secret: A Tale of the Pirate Cays and Lagoons of Cuba"),
    (21109,"Big Game: A Story for Girls"), (21127,"The Mystics: A Novel"), (21223,"The Carbonels"),
    (21234,"The Gold that Glitters The Mistakes of Jenny Lavender"), (21270,"Five Hundred Dollars; or, Jacob Marlowe's Secret"), (21311,"Gil the Gunner: The Youngest Officer in the East"),
    (21329,"The Nabob, Vol. 2 (of 2)"), (21360,"Old Gold: The Cruise of the \"Jason\" Brig"), (21371,"Our Soldier Boy"),
    (21388,"Exiled for the Faith: A Tale of the Huguenot Persecution"), (21431,"Mary Powell & Deborah's Diary"), (21456,"The Cruise of the \"Dainty\"; Or, Rovings in the Pacific"),
    (21476,"Salt Water: The Sea Life and Adventures of Neil D'Arcy the Midshipman"), (21490,"The two supercargoes"), (21543,"French Pathfinders in North America"),
    (21580,"The Pirate"), (21640,"A Bid for Fortune; Or, Dr. Nikola's Vendetta"), (21698,"Rivers of Ice"),
    (21712,"The Young Fur Traders"), (21727,"Digging for Gold: Adventures in California"), (21745,"The Life of a Ship"),
    (21756,"Philosopher Jack"), (21789,"A Discourse of Life and Death, by Mornay; and Antonius by Garnier"), (21823,"The Butterfly's Ball and the Grasshopper's Feast"),
    (21868,"French and Oriental Love in a Harem"), (21913,"The Talking Leaves: An Indian Story"), (21937,"Modern Icelandic Plays Eyvind of the Hills; The Hraun Farm"),
    (21973,"Anecdotes of the Habits and Instinct of Animals"), (22004,"The Genius"), (22083,"Myths and Legends of the Great Plains"),
    (22188,"The Comedies of Terence Literally Translated into English Prose, with Notes"), (22232,"The Carved Cupboard"), (22272,"Young Mr. Barter's Repentance From \"Schwartz\" by David Christie Murray"),
    (22291,"Odd"), (22334,"In Kings' Byways"), (22406,"The Little People of the Snow"),
    (22496,"The Settlers in Canada"), (22654,"The Doctor of Pimlico: Being the Disclosure of a Great Crime"), (22701,"The Blindman's World 1898"),
    (22707,"Potts's Painless Cure 1898"), (22714,"Deserted 1898"), (22757,"Debts of Honor"),
    (22839,"Jesse Cliffe"), (22845,"The Beauty Of The Village"), (22972,"Rollo in Holland"),
    (23005,"Eli First published in the \"Century Magazine\""), (23016,"P'laski's Tunament 1891"), (23049,"Old Jack"),
    (23062,"The Broken Cup"), (23074,"A Voyage round the World A book for boys"), (23120,"The King's Daughters"),
    (23140,"The Death Shot: A Story Retold"), (23167,"The Man in the Reservoir"), (23177,"The Inmate Of The Dungeon 1894"),
    (23188,"Michael Penguyne; Or, Fisher Life on the Cornish Coast"), (23229,"For Love of the King: A Burmese Masque"), (23252,"The Indian On The Trail From \"Mackinac And Lake Stories\", 1899"),
    (23266,"Janet's Love and Service"), (23275,"The Peasant and the Prince"), (23327,"Lodusky"),
    (23356,"A Struggle For Life"), (23362,"Mademoiselle Olympe Zabriski"), (23378,"Tales of the Sea, and of Our Jack Tars"),
    (23447,"Uncle Sam's Boys in the Philippines; or, Following the Flag against the Moros"), (23497,"Through Forest and Stream: The Quest of the Quetzal"), (23510,"The Sheriffs Bluff 1908"),
    (23521,"The Sleeping Beauty Picture Book"), (23550,"Una of the hill country 1911"), (23557,"The Crucial Moment 1911"),
    (23619,"The Royal Picture Alphabet"), (23633,"His \"day in court\" 1895"), (23678,"Tales of Fantasy and Fact"),
    (23699,"Abijah's Bubble"), (23744,"Ahead of the Army"), (23789,"Cruel as the grave"),
    (23807,"The Uncle of an Angel 1891"), (23832,"Summerfield or, Life on a Farm"), (23987,"The Torch Bearer: A Camp Fire Girls' Story"),
    (24024,"Ups and Downs in the Life of a Distressed Gentleman"), (24097,"The Story of Red Feather: A Tale of the American Frontier"), (24182,"Rollo in London"),
    (24353,"Wired Love: A Romance of Dots and Dashes"), (24421,"The Story of Gunnlaug the Worm-Tongue and Raven the Skald 1875"), (24520,"Harbor Tales Down North With an Appreciation by Wilfred T. Grenfell, M.D."),
    (24584,"Man Overboard!"), (24632,"The Fifth Form at Saint Dominic's: A School Story"), (24716,"The heart of Happy Hollow"),
    (24761,"The Rivals: A Comedy"), (24807,"A Memory of the Southern Seas 1904"), (24837,"The Trader's Wife 1901"),
    (24909,"The Golden Magnet"), (24999,"The Strange Adventure of James Shervinton 1902"), (25053,"The Temptation of St. Antony; Or, A Revelation of the Soul"),
    (25107,"Sarréo 1901"), (25163,"At Good Old Siwash"), (25206,"Rollo's Philosophy. [Air]"),
    (25356,"Aunt Madge's Story"), (25432,"The Baby's Bouquet: A Fresh Bunch of Rhymes and Tunes"), (25466,"Little Bobtail; or, The Wreck of the Penobscot."),
    (25487,"Peck's Bad Boy and His Pa 1883"), (25510,"Betty Vivian: A Story of Haddo Court School"), (25555,"Fairy Tales of the Slav Peasants and Herdsmen"),
    (25596,"The Keepers of the Trail: A Story of the Great Woods"), (25719,"The Privateer's-Man, One hundred Years Ago"), (25768,"Tartarin on the Alps"),
    (25836,"Young Hilda at the Wars"), (25870,"A World of Girls: The Story of a School"), (25948,"Fifty-Two Stories For Girls"),
    (25993,"With Cochrane the Dauntless"), (26024,"Marge Askinforit"), (26135,"Love at Paddington"),
    (26182,"The Rover Boys on the Plains; Or, The Mystery of Red Rock Ranch"), (26218,"The Young Oarsmen of Lakeview"), (26281,"Happy-Thought Hall"),
    (26389,"Dorothy on a Ranch"), (26451,"A Stable for Nightmares; or, Weird Tales"), (26539,"The Rover Boys at Big Horn Ranch; Or, The Cowboys' Double Round-Up"),
    (26657,"The Motor Pirate"), (26755,"Cornwall's Wonderland"), (26885,"The Looking-Glass for the Mind; or, Intellectual Mirror"),
    (26987,"The Brown Mouse"), (27086,"The Dodge Club; Or, Italy in MDCCCLIX"), (27202,"Wagner, the Wehr-Wolf"),
    (27321,"Fairy Book"), (27400,"The Martian: A Novel"), (27550,"The Mother"),
    (27678,"Nine Little Goslings"), (27712,"Sir Harry Hotspur of Humblethwaite"), (27786,"The Rough Road"),
    (27906,"The Voyage of the Aurora"), (27935,"Under Fire: A Tale of New England Village Life"), (27983,"The Orphans of Glen Elder"),
    (28033,"The Wild Huntress: Love in the Wilderness"), (28149,"Her Ladyship's Elephant"), (28237,"A Vanished Hand"),
    (28331,"The Young Ranchers; Or, Fighting the Sioux"), (28435,"The Cryptogram: A Novel"), (28493,"Baby Nightcaps"),
    (28565,"Good Luck"), (28637,"The Marriage of Elinor"), (28671,"The Adventures of a Bear, and a Great Bear Too"),
    (28716,"Little Mittens for The Little Darlings Being the Second Book of the Series"), (28776,"Stuyvesant: A Franconia Story"), (28856,"Donald and Dorothy"),
    (28966,"A Dear Little Girl at School"), (29042,"A Tangled Tale"), (29130,"Billy Topsail & Company: A Story for Boys"),
    (29297,"Among the Brigands"), (29413,"The Voyages and Adventures of Captain Hatteras"), (29616,"Two Arrows: A Story of Red and White"),
    (29743,"The Missionary"), (29824,"Diana"), (29868,"Love and Lucy"),
    (1342,"Pride and Prejudice"), (84,"Frankenstein"), (11,"Alice's Adventures in Wonderland"),
    (1661,"Sherlock Holmes"), (1400,"Great Expectations"), (2701,"Moby Dick"),
    (2814,"Dubliners"), (219,"Heart of Darkness"), (158,"Emma"),
    (161,"Sense and Sensibility"), (105,"Persuasion"), (1260,"Jane Eyre"),
    (768,"Wuthering Heights"), (345,"Dracula"), (174,"The Picture of Dorian Gray"),
    (35,"The Time Machine"), (36,"The War of the Worlds"), (74,"Tom Sawyer"),
    (514,"Little Women"), (120,"Treasure Island"), (12,"Through the Looking-Glass"),
    (844,"The Importance of Being Earnest (play)"), (3825,"Pygmalion (play)"), (1513,"Romeo and Juliet (play)"),
];
const ORIGINAL_BOOKS: usize = 24; // appended last; already read
const FEEDS: &[(&str,&str,&str)] = &[
    ("NASA Science","https://science.nasa.gov/feed/","US gov public domain"),
    ("NASA Technology","https://www.nasa.gov/technology/feed/","US gov public domain"),
    ("NIST News","https://www.nist.gov/news-events/news/rss.xml","US gov public domain"),
    ("NIST Information Technology","https://www.nist.gov/news-events/information%20technology/rss.xml","US gov public domain"),
    ("PLOS ONE","https://journals.plos.org/plosone/feed/atom","CC BY"),
    ("PLOS Computational Biology","https://journals.plos.org/ploscompbiol/feed/atom","CC BY"),
    ("eLife","https://elifesciences.org/rss/recent.xml","CC BY"),
    ("Rust Blog","https://blog.rust-lang.org/feed.xml","MIT/Apache-2.0"),
    ("Stack Overflow rust","https://stackoverflow.com/feeds/tag?tagnames=rust&sort=newest","CC BY-SA"),
    ("Stack Overflow python","https://stackoverflow.com/feeds/tag?tagnames=python&sort=newest","CC BY-SA"),
    ("Stack Overflow machine-learning","https://stackoverflow.com/feeds/tag?tagnames=machine-learning&sort=newest","CC BY-SA")];
const CODE_TEXTS: &[(&str,&str)] = &[
    ("Aegis README (code/docs)","https://raw.githubusercontent.com/SimoesCTT/aegis-ai-blocker/main/README.md"),
    ("Phase Forge README (code/docs)","https://raw.githubusercontent.com/SimoesCTT/phase-forge/main/README.md"),
    ("UniC README (code/docs)","https://raw.githubusercontent.com/SimoesCTT/UniC/main/README.md")];
const PEERS: &[&str] = &["https://phase-forge.onrender.com/health",
                         "https://phase-forge-v4h3.onrender.com/health"];

fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
fn env(k:&str,d:&str)->String{ std::env::var(k).unwrap_or_else(|_|d.into()) }
fn env_u64(k:&str,d:u64)->u64{ env(k,"").parse().unwrap_or(d) }
fn shift() -> usize { // hostname shard, same idea as Python INSTANCE_SHIFT
    let h = env("RENDER_EXTERNAL_HOSTNAME","local");
    let mut x: u64 = 1469598103934665603;
    for b in h.bytes() { x ^= b as u64; x = x.wrapping_mul(1099511628211); }
    (x % 100000) as usize
}
fn sym_id(c: u8) -> usize {
    let c = c.to_ascii_lowercase();
    ALPHABET.iter().position(|&a| a == c).unwrap_or(0)
}
fn codebook_phase(sym: usize, osc: usize) -> f64 {
    let mut h = ((sym as u32).wrapping_mul(0x9E3779B1)
        ^ (osc as u32).wrapping_mul(0x85EBCA6B) ^ 0x27D4EB2F) as u32;
    h ^= h >> 15; h = h.wrapping_mul(0x2C1B3C6D);
    h ^= h >> 12; h = h.wrapping_mul(0x297A2D39);
    h ^= h >> 15;
    h as f64 / 4294967296.0 * std::f64::consts::TAU
}

struct Brain {
    seed: usize,
    cos_t: [f64; N], sin_t: [f64; N], decay: [f64; N],
    code_r: Vec<[f64; N]>, code_i: Vec<[f64; N]>,
    zr: [f64; N], zi: [f64; N],
    w: Vec<f64>, // NSYM x DIM row-major
    tri: Vec<[usize;3]>, // QTRI sampled triple indices (precomputed)
    quad: Vec<[usize;4]>, // QQUAD sampled quadruple indices
    quint: Vec<[usize;5]>, // QQUINT sampled quintuple indices
    steps: u64, correct: u64, offset: usize, commits: u64,
    book: String, source: String, book_id: u32, catalogue_idx: i64,
}
impl Brain {
    fn new(seed: usize) -> Self {
        let sh = seed as f64 * 0.37;
        let (lo, hi) = (0.02f64.ln(), 1.2f64.ln());
        let (mut cos_t, mut sin_t, mut decay) = ([0.0;N],[0.0;N],[0.0;N]);
        for i in 0..N {
            let t = (lo + i as f64/(N-1) as f64*(hi-lo)).exp();
            cos_t[i] = (t + sh*0.01).cos(); sin_t[i] = (t + sh*0.01).sin();
            decay[i] = (1.0 - 0.75*t).clamp(0.5, 0.995);
        }
        let mut code_r = vec![[0.0;N]; NSYM];
        let mut code_i = vec![[0.0;N]; NSYM];
        for s in 0..NSYM { for i in 0..N {
            let p = codebook_phase(s,i) + if seed==0 {0.0} else {sh};
            code_r[s][i] = p.cos(); code_i[s][i] = p.sin();
        }}
        let tri: Vec<[usize;3]> = (0..TUPLE_M)
            .map(|t| [tuple_index(t,0,3,N), tuple_index(t,1,3,N), tuple_index(t,2,3,N)])
            .collect();
        let quad: Vec<[usize;4]> = (0..TUPLE_M)
            .map(|t| [tuple_index(t,0,4,N), tuple_index(t,1,4,N),
                      tuple_index(t,2,4,N), tuple_index(t,3,4,N)])
            .collect();
        let quint: Vec<[usize;5]> = (0..TUPLE_M)
            .map(|t| [tuple_index(t,0,5,N), tuple_index(t,1,5,N),
                      tuple_index(t,2,5,N), tuple_index(t,3,5,N),
                      tuple_index(t,4,5,N)])
            .collect();
        Brain { seed, cos_t, sin_t, decay, code_r, code_i, tri, quad, quint,
            zr:[0.0;N], zi:[0.0;N], w: vec![0.0; NSYM*DIM],
            steps:0, correct:0, offset:0, commits:0,
            book:String::new(), source:String::new(), book_id:0, catalogue_idx:-1 }
    }
    fn step(&mut self, sym: usize) {
        let (pr, pi) = (self.zr, self.zi);
        for i in 0..N {
            let prev = if i==0 {N-1} else {i-1};
            let rr = self.decay[i]*(self.cos_t[i]*pr[i]-self.sin_t[i]*pi[i]);
            let ri = self.decay[i]*(self.sin_t[i]*pr[i]+self.cos_t[i]*pi[i]);
            let cr = COUPLING*(GC*pr[prev]-GS*pi[prev]);
            let ci = COUPLING*(GS*pr[prev]+GC*pi[prev]);
            let mut zr = rr+cr+ALPHA*self.code_r[sym][i];
            let mut zi = ri+ci+ALPHA*self.code_i[sym][i];
            let m = (zr*zr+zi*zi).sqrt();
            if m > 3.0 { zr *= 3.0/m; zi *= 3.0/m; }
            self.zr[i]=zr; self.zi[i]=zi;
        }
    }
    fn features(&self, f: &mut [f64; DIM]) {
        let half = N/2;
        f[..N].copy_from_slice(&self.zr);
        f[N..2*N].copy_from_slice(&self.zi);
        for i in 0..half {
            let (a,b,c,d) = (self.zr[i],self.zi[i],self.zr[i+half],self.zi[i+half]);
            f[2*N+i] = a*c-b*d;            // qpair z_i*z_j re
            f[2*N+half+i] = a*d+b*c;       // qpair z_i*z_j im
            f[3*N+i] = a*c+b*d;            // qpair z_i*conj(z_j) re
            f[3*N+half+i] = b*c-a*d;       // qpair z_i*conj(z_j) im
        }
        for i in 0..N { f[4*N+i] = self.zr[i]*self.zr[i]+self.zi[i]*self.zi[i]; } // qborn
        // QTRI+QQUAD+QQUINT (2026-12-30, Americo order, applied
        // stack-wide): 1000 fixed sampled raw triples, quadruples and
        // quintuples as phase products + last-conjugated variant,
        // blocks prod_r/prod_i/conj_r/conj_i per order — identical
        // maths/order to symbol-bridge flags 128/256/512 and webpage
        // JS. Combinations are not tokens: the phase state superposes
        // them implicitly; these are measurements of it. New weights
        // zero-initialised on state migration, prior learning exact.
        // Screen honesty: triples cloze 29.25 vs 28.92 baseline,
        // quadruples 25.83 (lost), quintuples unmeasured — included
        // on Americo's call; online learning trains them live.
        let mut base = 5*N;
        for (ord, tuples) in [(3usize, &self.tri.iter().map(|a| a.as_slice()).collect::<Vec<_>>()),
                              (4, &self.quad.iter().map(|a| a.as_slice()).collect::<Vec<_>>()),
                              (5, &self.quint.iter().map(|a| a.as_slice()).collect::<Vec<_>>())] {
            for (t, idx) in tuples.iter().enumerate() {
                let (mut ar, mut ai) = (1.0f64, 0.0f64);
                let (mut br, mut bi) = (1.0f64, 0.0f64);
                for (k, &i) in idx.iter().enumerate() {
                    let (zr, zi) = (self.zr[i], self.zi[i]);
                    let nr = ar*zr - ai*zi; ai = ar*zi + ai*zr; ar = nr;
                    let z2 = if k == ord - 1 { -zi } else { zi };
                    let nr = br*zr - bi*z2; bi = br*z2 + bi*zr; br = nr;
                }
                // Scale by order: raw tuple products (|z|^3..|z|^5)
                // swamped NLMS norm + int8 quantisation and poisoned
                // the webpage merge (2026-12-30 regression). Webpage
                // JS mirror and Python fallback use identical scales.
                let sc = match ord { 3 => 0.25, 4 => 0.125, _ => 0.0625 };
                f[base+t] = ar*sc; f[base+TUPLE_M+t] = ai*sc;
                f[base+2*TUPLE_M+t] = br*sc; f[base+3*TUPLE_M+t] = bi*sc;
            }
            base += 4*TUPLE_M;
        }
    }
    fn scores(&self, f:&[f64;DIM]) -> [f64;NSYM] {
        let mut sc=[0.0;NSYM];
        for s in 0..NSYM {
            let row=&self.w[s*DIM..(s+1)*DIM];
            sc[s]=row.iter().zip(f.iter()).map(|(a,b)|a*b).sum();
        } sc
    }
    fn learn_char(&mut self, sym: usize, nxt: usize) {
        self.step(sym);
        let mut f=[0.0;DIM]; self.features(&mut f);
        let mut sc=self.scores(&f);
        if sc.iter().any(|v|!v.is_finite()){
            for v in self.w.iter_mut(){ if !v.is_finite(){*v=0.0;} }
            sc=self.scores(&f);
            for v in sc.iter_mut(){ if !v.is_finite(){*v=0.0;} }
        }
        let pred=(0..NSYM).max_by(|&a,&b|sc[a].total_cmp(&sc[b])).unwrap();
        if pred==nxt { self.correct+=1; }
        let norm: f64 = f.iter().map(|x|x*x).sum::<f64>()+1.0;
        for s in 0..NSYM {
            let err=(if s==nxt{1.0}else{0.0})-sc[s];
            if err.abs()>1e-9 {
                let g=LR*err/norm;
                for (w,x) in self.w[s*DIM..(s+1)*DIM].iter_mut().zip(f.iter()) { *w+=g*x; }
            }
        }
        self.steps+=1;
    }
    fn learn_ids(&mut self, ids:&[u8]) {
        for k in 0..ids.len().saturating_sub(1) { self.learn_char(ids[k] as usize,ids[k+1] as usize); }
    }
}

struct Shared {
    brains: Vec<Mutex<Brain>>,
    books_read: Mutex<HashSet<u32>>,
    feed_seen: Mutex<HashSet<String>>,
    feed_items: Mutex<u64>, feed_chars: Mutex<u64>, feed_polls: Mutex<u64>,
    feed_last: Mutex<u64>, feed_errors: Mutex<HashMap<String,String>>,
    feed_active: AtomicUsize,
    t_dolly: Mutex<usize>, t_oasst: Mutex<usize>, t_items: Mutex<u64>,
    t_chars: Mutex<u64>, t_cycles: Mutex<u64>, t_live_calls: Mutex<u64>,
    t_live_items: Mutex<u64>, t_last: Mutex<u64>,
    t_errors: Mutex<HashMap<String,String>>,
    robots: Mutex<HashMap<String, Option<Vec<String>>>>,
    weights_cache: Mutex<Option<(u64,String)>>,
    steps_cache: Mutex<Vec<u64>>,
    started: u64,
}
impl Shared {
    fn total_steps(&self)->u64{ self.brains.iter().map(|b|b.lock().unwrap_or_else(|e|e.into_inner()).steps).sum() }
}
fn trunc(s:&str,n:usize)->&str{let mut e=s.len().min(n);while e>0&&!s.is_char_boundary(e){e-=1;}&s[..e]}
fn sha16(s:&str)->String{ // FNV-1a hex, dedupe only (not security)
    let mut x:u64=1469598103934665603;
    for b in s.bytes(){x^=b as u64;x=x.wrapping_mul(1099511628211);}
    format!("{:016x}",x)
}
fn jesc(s:&str)->String{
    let mut o=String::with_capacity(s.len()+2);
    for c in s.chars(){match c{'"'=>o.push_str("\\\""),'\\'=>o.push_str("\\\\"),
        '\n'=>o.push_str("\\n"),'\r'=>o.push_str("\\r"),'\t'=>o.push_str("\\t"),
        c if (c as u32)<0x20=>o.push_str(&format!("\\u{:04x}",c as u32)),c=>o.push(c)}}
    o
}
// --- HTTPS via curl, fallback python3 urllib (std Rust has no TLS) ---
static FETCH_LOCK: Mutex<()> = Mutex::new(());
static LEARN_LOCK: Mutex<()> = Mutex::new(()); // one learner at a time: 0.1 CPU, health must breathe
static BOOK_TURN: AtomicUsize = AtomicUsize::new(0); // round-robin: no brain starves
fn run_fetch(url:&str, post:Option<&str>, headers:&[String]) -> Option<String> {
    let _guard = FETCH_LOCK.lock().unwrap_or_else(|e|e.into_inner()); // serialize HTTPS subprocesses: free-tier memory
    let mut cmd=Command::new("curl");
    cmd.args(["-sL","--max-time","60","-A",
        "phase-forge-render (licence-clean learner; +https://simoesctt.github.io/phase-forge/)"]);
    for h in headers { cmd.args(["-H",h]); }
    if let Some(p)=post { cmd.args(["--data-binary",p]); }
    cmd.arg(url).stdout(Stdio::piped()).stderr(Stdio::null());
    if let Ok(out)=cmd.output() {
        if out.status.success() && !out.stdout.is_empty() {
            return Some(String::from_utf8_lossy(&out.stdout).into_owned());
        }
    }
    // fallback: python3 urllib, url+payload via stdin JSON-ish lines
    let script="import sys,urllib.request,json\n\
        d=json.load(sys.stdin)\n\
        req=urllib.request.Request(d['url'],data=(d['post'].encode() if d.get('post') else None),headers=d.get('headers') or {})\n\
        req.add_header('User-Agent','phase-forge-render (licence-clean learner)')\n\
        sys.stdout.write(urllib.request.urlopen(req,timeout=60).read().decode('utf-8','ignore'))";
    let payload=format!("{{\"url\":\"{}\",\"post\":{},\"headers\":{{{}}}}}",
        jesc(url), post.map(|p|format!("\"{}\"",jesc(p))).unwrap_or("null".into()),
        headers.iter().filter_map(|h|h.split_once(": "))
            .map(|(k,v)|format!("\"{}\":\"{}\"",jesc(k),jesc(v))).collect::<Vec<_>>().join(","));
    let mut child=Command::new("python3").args(["-c",script])
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().ok()?;
    child.stdin.as_mut()?.write_all(payload.as_bytes()).ok()?;
    let out=child.wait_with_output().ok()?;
    if out.stdout.is_empty(){None}else{Some(String::from_utf8_lossy(&out.stdout).into_owned())}
}
fn host_of(url:&str)->String{
    url.split("://").nth(1).unwrap_or("").split('/').next().unwrap_or("").to_string()
}
fn robots_allow(sh:&Shared,url:&str)->bool{
    let host=host_of(url);
    {
        let cache=sh.robots.lock().unwrap_or_else(|e|e.into_inner());
        if let Some(r)=cache.get(&host){ return check_robots(r,url); }
    }
    let rules=run_fetch(&format!("https://{}/robots.txt",host),None,&[]).map(|txt|{
        let mut dis=Vec::new(); let mut applies=false;
        for line in txt.lines(){
            let l=line.split('#').next().unwrap_or("").trim();
            if let Some((k,v))=l.split_once(':'){
                match k.trim().to_ascii_lowercase().as_str(){
                    "user-agent"=>{let v=v.trim();applies=v=="*"||v.eq_ignore_ascii_case("phase-forge-render");}
                    "disallow" if applies && !v.trim().is_empty()=>dis.push(v.trim().to_string()),
                    _=>{}
                }
            }
        } dis
    });
    let ok=check_robots(&rules,url);
    sh.robots.lock().unwrap_or_else(|e|e.into_inner()).insert(host,rules);
    ok
}
fn check_robots(rules:&Option<Vec<String>>,url:&str)->bool{
    match rules{None=>true,Some(dis)=>{
        let path=url.splitn(4,'/').nth(3).map(|p|format!("/{}",p)).unwrap_or("/".into());
        !dis.iter().any(|d|path.starts_with(d.as_str()))
    }}
}
fn fetch_text(sh:&Shared,url:&str)->Result<String,String>{
    if !robots_allow(sh,url){return Err(format!("robots.txt disallows {}",url));}
    run_fetch(url,None,&[]).ok_or_else(||format!("fetch failed {}",url))
}
fn fetch_book(sh:&Shared,gid:u32)->Result<String,String>{
    // Older Gutenberg texts may lack the -0.txt UTF-8 file; try the
    // cache/epub plain text and the -8.txt variant before giving up.
    let mut last_err=String::new(); let mut t=String::new();
    for url in [format!("https://www.gutenberg.org/files/{}/{}-0.txt",gid,gid),
                format!("https://www.gutenberg.org/cache/epub/{}/pg{}.txt",gid,gid),
                format!("https://www.gutenberg.org/files/{}/{}-8.txt",gid,gid)]{
        match fetch_text(sh,&url){ Ok(x)=>{t=x;break;} Err(e)=>last_err=e }
    }
    if t.is_empty(){ return Err(last_err); }
    if let Some(i)=t.find("*** START OF"){ if let Some(j)=t[i..].find("***"){ t=t[i+j+3..].to_string(); } }
    if let Some(i)=t.find("*** END OF"){ t.truncate(i); }
    Ok(t)
}
fn learn_text(sh:&Shared,brain:usize,text:&str,label:&str,priority:bool)->usize{
    let ids:Vec<u8>=text.bytes().map(|c|sym_id(c) as u8).collect();
    if priority{sh.feed_active.fetch_add(1,Ordering::SeqCst);}
    let n=ids.len().saturating_sub(1);
    // chunked so HTTP/other brains interleave; chunk 201->21 and
    // sleep 20->100ms with the dim-12640 tuple readout: first live
    // deploy saturated 0.1 CPU and /health timed out / restarted.
    for seg in ids.chunks(20){
        {
            let _g=LEARN_LOCK.lock().unwrap_or_else(|e|e.into_inner());
            let mut b=sh.brains[brain].lock().unwrap_or_else(|e|e.into_inner());
            b.source=label.to_string();
            b.learn_ids(seg);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    if priority{sh.feed_active.fetch_sub(1,Ordering::SeqCst);}
    n
}

// --- minimal JSON extraction (state/feed/teacher shapes we know) ---
fn json_nums_after(s:&str,key:&str)->Vec<f64>{
    // numbers inside the array following "key":
    let pat=format!("\"{}\"",key);
    let Some(mut i)=s.find(&pat) else {return vec![]};
    i+=pat.len();
    let Some(rel)=s[i..].find('[') else {return vec![]};
    let start=i+rel; let mut depth=0; let mut end=start;
    for (j,c) in s[start..].char_indices(){
        match c{'['=>depth+=1,']'=>{depth-=1;if depth==0{end=start+j;break;}}_=>{}}
    }
    s[start..=end].split(|c:char|!(c.is_ascii_digit()||c=='-'||c=='.'||c=='e'||c=='E'||c=='+'))
        .filter(|t|t.chars().any(|c|c.is_ascii_digit()))
        .filter_map(|t|t.parse().ok()).collect()
}
fn json_u64(s:&str,key:&str)->Option<u64>{
    let pat=format!("\"{}\"",key); let i=s.find(&pat)?+pat.len();
    let rest=s[i..].trim_start_matches(|c:char|c==':'||c.is_whitespace());
    rest.chars().take_while(|c|c.is_ascii_digit()).collect::<String>().parse().ok()
}
fn json_strs(s:&str)->Vec<String>{ // all string literals, unescaped
    let mut out=Vec::new(); let b:Vec<char>=s.chars().collect(); let mut i=0;
    while i<b.len(){
        if b[i]=='"'{
            let mut cur=String::new(); i+=1;
            while i<b.len() && b[i]!='"'{
                if b[i]=='\\' && i+1<b.len(){
                    i+=1;
                    match b[i]{'n'=>cur.push('\n'),'t'=>cur.push('\t'),'r'=>cur.push('\r'),
                        'u' if i+4<b.len()=>{let h:String=b[i+1..i+5].iter().collect();
                            if let Ok(n)=u32::from_str_radix(&h,16){
                                if let Some(c)=char::from_u32(n){cur.push(c);} }
                            i+=4;}
                        c=>cur.push(c)}
                } else {cur.push(b[i]);}
                i+=1;
            }
            out.push(cur);
        }
        i+=1;
    } out
}
fn field_str(obj:&str,key:&str)->Option<String>{
    let pat=format!("\"{}\"",key); let i=obj.find(&pat)?+pat.len();
    let rest=&obj[i..]; let q=rest.find('"')?;
    json_strs(&rest[q..]).into_iter().next()
}
fn b64(data:&[u8])->String{
    const T:&[u8]=b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut o=String::new();
    for c in data.chunks(3){
        let n=((c[0] as u32)<<16)|((*c.get(1).unwrap_or(&0) as u32)<<8)|(*c.get(2).unwrap_or(&0) as u32);
        o.push(T[(n>>18) as usize&63] as char); o.push(T[(n>>12) as usize&63] as char);
        o.push(if c.len()>1{T[(n>>6) as usize&63] as char}else{'='});
        o.push(if c.len()>2{T[n as usize&63] as char}else{'='});
    } o
}
fn json_f64(txt:&str,key:&str)->Option<f64>{
    let pat=format!("\"{}\":",key);
    let i=txt.find(&pat)?+pat.len();
    let rest=txt[i..].trim_start();
    let end=rest.find(|c:char|!(c.is_ascii_digit()||c=='.'||c=='-'||c=='e'||c=='E'||c=='+')).unwrap_or(rest.len());
    rest[..end].parse().ok()
}
fn unb64(s:&str)->Vec<u8>{
    let val=|c:u8|->u32{match c{b'A'..=b'Z'=>(c-b'A') as u32,b'a'..=b'z'=>(c-b'a'+26) as u32,
        b'0'..=b'9'=>(c-b'0'+52) as u32,b'+'=>62,b'/'=>63,_=>0}};
    let b=s.as_bytes(); let mut o=Vec::new();
    for c in b.chunks(4){
        if c.len()<2{break;}
        let n=(val(c[0])<<18)|(val(c[1])<<12)|
            if c.len()>2&&c[2]!=b'=' {val(c[2])<<6}else{0}|
            if c.len()>3&&c[3]!=b'=' {val(c[3])}else{0};
        o.push((n>>16) as u8);
        if c.len()>2&&c[2]!=b'='{o.push((n>>8) as u8);}
        if c.len()>3&&c[3]!=b'='{o.push(n as u8);}
    } o
}
fn brain_state_json(b:&Brain,with_w:bool)->String{
    let acc=if b.steps>0{b.correct as f64/b.steps as f64}else{0.0};
    let mut s=format!("{{\"steps\":{},\"correct\":{},\"accuracy\":{:.4},\"book\":\"{}\",\"source\":\"{}\",\"offset\":{},\"commits\":{},\"book_id\":{},\"catalogue_idx\":{},\"seed\":{},\"updated_unix\":{},\"quantum\":\"qpair+qborn+qtri+qquad+qquint\",\"dim\":{},\"engine\":\"rust\"",
        b.steps,b.correct,acc,jesc(&b.book),jesc(&b.source),b.offset,b.commits,b.book_id,b.catalogue_idx,b.seed,now(),DIM);
    if with_w{
        // int8+b64 (dim-3640 float text was ~2MB/brain and formatting
        // it saturated free CPU); load_state reads W_b64 or legacy W.
        let max=b.w.iter().fold(0.0f64,|a,&v|a.max(v.abs()));
        let scale=if max>0.0{max/127.0}else{1.0};
        let bytes:Vec<u8>=b.w.iter().map(|&v|{
            let q=(v/scale).round().clamp(-127.0,127.0) as i8; q as u8
        }).collect();
        s.push_str(&format!(",\"w_scale\":{:.10},\"W_b64\":\"{}\"",scale,b64(&bytes)));
    }
    s.push_str(",\"note\":\"Phase Forge Render learner (Rust core): 128 phasors, AERA Quantum qpair+qborn+qtri+qquad+qquint, NLMS readout, licence-clean diet. GitHub is its memory.\"}");
    s
}
fn load_state(sh:&Shared){
    let url=format!("https://raw.githubusercontent.com/{}/main/{}",REPO,state_path());
    let Some(txt)=run_fetch(&url,None,&[]) else {
        println!("no prior GitHub state (fresh brain)"); return; };
    // split per-brain objects by "seed": occurrences inside brains array
    let brains_part=txt.split("\"brains\"").nth(1).unwrap_or(&txt);
    let chunks:Vec<&str>=brains_part.split("\"steps\"").collect();
    for (bi,chunk) in chunks.iter().skip(1).take(sh.brains.len()).enumerate(){
        let full=format!("\"steps\"{}",chunk);
        let w=match field_str(&full,"W_b64"){
            Some(b64s)=>{
                let scale=json_f64(&full,"w_scale").unwrap_or(1.0);
                unb64(&b64s).iter().map(|&x|(x as i8) as f64*scale).collect::<Vec<f64>>()
            }
            None=>json_nums_after(&full,"W"),
        };
        let mut b=sh.brains[bi].lock().unwrap_or_else(|e|e.into_inner());
        if w.len()>=NSYM*DIM{ b.w=w[..NSYM*DIM].to_vec(); }
        else if !w.is_empty(){ // migrate narrower readout (e.g. dim-640
            // pre-QTRI state) by zero-pad per row: every learned weight
            // and step preserved, new QTRI block starts at exactly 0
            let row=w.len()/NSYM;
            for r in 0..NSYM{ for c in 0..row.min(DIM){ b.w[r*DIM+c]=w[r*row+c]; } }
        }
        b.steps=json_u64(&full,"steps").unwrap_or(0);
        b.correct=json_u64(&full,"correct").unwrap_or(0);
        b.offset=json_u64(&full,"offset").unwrap_or(0) as usize;
        b.commits=json_u64(&full,"commits").unwrap_or(0);
        b.book_id=json_u64(&full,"book_id").unwrap_or(0) as u32;
        b.catalogue_idx=json_u64(&full,"catalogue_idx").map(|v|v as i64).unwrap_or(-1);
    }
    if let Some(i)=txt.find("\"feed_seen\""){
        let end=txt[i..].find(']').map(|j|i+j).unwrap_or(txt.len());
        let seen:HashSet<String>=json_strs(&txt[i..end]).into_iter().skip(1).collect();
        *sh.feed_seen.lock().unwrap_or_else(|e|e.into_inner())=seen;
    }
    if let Some(i)=txt.find("\"books_read\""){
        let end=txt[i..].find(']').map(|j|i+j).unwrap_or(txt.len());
        let mut read=sh.books_read.lock().unwrap_or_else(|e|e.into_inner());
        for n in json_nums_after(&txt[i..end],"books_read"){ read.insert(n as u32); }
    }
    *sh.feed_items.lock().unwrap_or_else(|e|e.into_inner())=json_u64(&txt,"feed_items_learned").unwrap_or(0);
    if let Some(t)=txt.split("\"teacher\"").nth(1){
        if let Some(v)=json_u64(t,"dolly_offset"){*sh.t_dolly.lock().unwrap_or_else(|e|e.into_inner())=(v as usize)%15011;}
        if let Some(v)=json_u64(t,"oasst_offset"){*sh.t_oasst.lock().unwrap_or_else(|e|e.into_inner())=(v as usize)%84437;}
        *sh.t_items.lock().unwrap_or_else(|e|e.into_inner())=json_u64(t,"items_learned").unwrap_or(0);
        *sh.t_chars.lock().unwrap_or_else(|e|e.into_inner())=json_u64(t,"chars_learned").unwrap_or(0);
    }
    println!("resumed from GitHub {}: steps={}",state_path(),sh.total_steps());
}
fn commit_state(sh:&Shared)->bool{
    let tok=env("GITHUB_TOKEN","");
    if tok.is_empty(){println!("GITHUB_TOKEN unset: state in memory only");return false;}
    let headers=vec![format!("Authorization: Bearer {}",tok),
        "Accept: application/vnd.github+json".into()];
    let api=format!("https://api.github.com/repos/{}/contents/{}",REPO,state_path());
    let cur=run_fetch(&api,None,&headers).unwrap_or_default();
    let sha=field_str(&cur,"sha").unwrap_or_default();
    let seen:Vec<String>={let s=sh.feed_seen.lock().unwrap_or_else(|e|e.into_inner());
        let mut v:Vec<String>=s.iter().cloned().collect();v.sort();
        v.into_iter().rev().take(4000).collect()};
    // Take LEARN_LOCK first: no learner can then hold a brain lock,
    // so serialising state never starves behind book learning.
    let brains:Vec<String>={let _g=LEARN_LOCK.lock().unwrap_or_else(|e|e.into_inner());
        sh.brains.iter()
        .map(|b|brain_state_json(&b.lock().unwrap_or_else(|e|e.into_inner()),true)).collect()};
    let read:Vec<String>={let s=sh.books_read.lock().unwrap_or_else(|e|e.into_inner());
        let mut v:Vec<u32>=s.iter().cloned().collect();v.sort();
        v.iter().map(|x|x.to_string()).collect()};
    let st=format!("{{\"reservoirs\":{},\"steps\":{},\"engine\":\"rust\",\"books_read\":[{}],\"brains\":[{}],\"feed_seen\":[{}],\"feed_items_learned\":{},\"teacher\":{{\"dolly_offset\":{},\"oasst_offset\":{},\"items_learned\":{},\"chars_learned\":{}}}}}",
        sh.brains.len(),sh.total_steps(),read.join(","),brains.join(","),
        seen.iter().map(|x|format!("\"{}\"",x)).collect::<Vec<_>>().join(","),
        *sh.feed_items.lock().unwrap_or_else(|e|e.into_inner()),*sh.t_dolly.lock().unwrap_or_else(|e|e.into_inner()),
        *sh.t_oasst.lock().unwrap_or_else(|e|e.into_inner()),*sh.t_items.lock().unwrap_or_else(|e|e.into_inner()),*sh.t_chars.lock().unwrap_or_else(|e|e.into_inner()));
    let payload=format!("{{\"message\":\"render: phase AI learned (Rust core), state committed [skip ci]\",\"content\":\"{}\",\"branch\":\"main\"{}}}",
        b64(st.as_bytes()), if sha.is_empty(){String::new()}else{format!(",\"sha\":\"{}\"",sha)});
    // PUT via curl (run_fetch POSTs; GitHub contents update needs PUT)
    let mut child=Command::new("curl").args(["-s","--max-time","90","-X","PUT",
        "-H",&format!("Authorization: Bearer {}",tok),
        "-H","Accept: application/vnd.github+json",
        "--data-binary","@-", &api])
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null())
        .spawn().ok();
    let mut resp=String::new();
    let ok=match child{
        Some(mut c)=>{let _=c.stdin.as_mut().unwrap().write_all(payload.as_bytes());
            drop(c.stdin.take());
            c.wait_with_output().map(|o|{resp=String::from_utf8_lossy(&o.stdout).into_owned();resp.contains("\"commit\"")}).unwrap_or(false)}
        None=>false};
    if !ok{ println!("state commit FAILED resp={}", &resp.chars().take(300).collect::<String>()); }
    if ok{
        { let mut b=sh.brains[0].lock().unwrap_or_else(|e|e.into_inner()); b.commits+=1; }
        // NOTE: total_steps() re-locks brain0; calling it while holding
        // that lock self-deadlocked the learner (2026-12-30 freeze).
        println!("state committed to GitHub (steps={})",sh.total_steps());
    }
    ok
}

fn clean_html(s:&str)->String{
    let mut o=String::new(); let mut tag=false;
    for c in s.chars(){match c{'<'=>tag=true,'>'=>{tag=false;o.push(' ');}
        c if !tag=>o.push(c),_=>{}}}
    o.replace("&amp;","&").replace("&lt;","<").replace("&gt;",">")
     .replace("&quot;","\"").replace("&#39;","'").replace("&nbsp;"," ")
     .split_whitespace().collect::<Vec<_>>().join(" ")
}
fn tag_text(block:&str,tags:&[&str])->String{
    for t in tags{
        for open in [format!("<{}>",t),format!("<{} ",t)]{
            if let Some(i)=block.find(&open){
                if let Some(gt)=block[i..].find('>'){
                    let rest=&block[i+gt+1..];
                    if let Some(end)=rest.find(&format!("</{}>",t)){
                        let inner=rest[..end].trim()
                            .trim_start_matches("<![CDATA[").trim_end_matches("]]>");
                        if !inner.is_empty(){return clean_html(inner);}
                    }
                }
            }
        }
    } String::new()
}
fn parse_feed(xml:&str)->Vec<(String,String,String)>{
    let mut items=Vec::new();
    for part in xml.split("<item").skip(1).chain(xml.split("<entry").skip(1)){
        let block=trunc(part,20000);
        let title=tag_text(block,&["title"]);
        let summary=tag_text(block,&["description","summary"]);
        let guid=tag_text(block,&["guid","id","link"]);
        if !title.is_empty()||!summary.is_empty(){
            items.push((if guid.is_empty(){title.clone()}else{guid},title,summary));
        }
        if items.len()>=20{break;}
    } items
}
fn extra_items(sh:&Shared)->Vec<(String,String,String,String)>{
    let mut out=Vec::new();
    // Wikipedia featured (CC BY-SA) — yesterday UTC approx via unix days
    let days=(now()/86400) as i64-1;
    let (y,m,d)=civil(days);
    if let Ok(txt)=fetch_text(sh,&format!(
        "https://api.wikimedia.org/feed/v1/wikipedia/en/featured/{:04}/{:02}/{:02}",y,m,d)){
        for chunk in txt.split("\"extract\"").skip(1).take(6){
            if let Some(ex)=json_strs(&format!("\"extract\"{}",chunk)).get(1){
                out.push(("Wikipedia featured".into(),sha16(ex),
                    "Wikipedia featured".into(),ex.clone()));
            }
        }
    } else { sh.feed_errors.lock().unwrap_or_else(|e|e.into_inner())
        .insert("Wikipedia featured".into(),"fetch failed".into()); }
    // Europe PMC CC-BY AI papers
    let q="%28%22machine%20learning%22%20OR%20%22artificial%20intelligence%22%29%20AND%20OPEN_ACCESS%3AY%20AND%20LICENSE%3A%22cc%20by%22";
    if let Ok(txt)=fetch_text(sh,&format!(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={}&format=json&pageSize=10&sort_date:y&resultType=core",q)){
        for chunk in txt.split("\"title\"").skip(1).take(10){
            let full=format!("\"title\"{}",chunk);
            if let Some(t)=json_strs(&full).get(1){
                let abs=field_str(&full,"abstractText").unwrap_or_default();
                out.push(("Europe PMC AI papers (CC-BY)".into(),sha16(t),t.clone(),clean_html(&abs)));
            }
        }
    }
    // OpenAlex CC-BY (may 429; graceful)
    if let Ok(txt)=fetch_text(sh,
        "https://api.openalex.org/works?filter=primary_location.license:cc-by,concepts.id:C154945302&sort=publication_date:desc&per-page=10&select=id,title,publication_date&mailto=amexsimoes@gmail.com"){
        for chunk in txt.split("\"title\"").skip(1).take(10){
            if let Some(t)=json_strs(&format!("\"title\"{}",chunk)).get(1){
                if !t.is_empty(){out.push(("OpenAlex AI papers (CC-BY)".into(),sha16(t),t.clone(),String::new()));}
            }
        }
    }
    out
}
fn civil(days:i64)->(i64,u32,u32){ // days since epoch -> y/m/d (Hinnant)
    let z=days+719468; let era=z.div_euclid(146097);
    let doe=z.rem_euclid(146097); let yoe=(doe-doe/1460+doe/36524-doe/146096)/365;
    let y=yoe+era*400; let doy=doe-(365*yoe+yoe/4-yoe/100);
    let mp=(5*doy+2)/153; let d=(doy-(153*mp+2)/5+1) as u32;
    let m=if mp<10{mp+3}else{mp-9} as u32;
    (if m<=2{y+1}else{y},m,d)
}
fn feed_learner(sh:Arc<Shared>){
    let poll=env_u64("FEED_POLL_SEC",1800);
    std::thread::sleep(Duration::from_secs(20));
    let mut turn=shift();
    loop{
        let mut budget=env_u64("FEED_CHAR_BUDGET",60000) as i64; // Rust: 10x Python diet/poll
        for (name,url,_lic) in FEEDS{
            match fetch_text(&sh,url){
                Ok(xml)=>{
                    sh.feed_errors.lock().unwrap_or_else(|e|e.into_inner()).remove(*name);
                    for (guid,title,summary) in parse_feed(&xml).into_iter().take(5){
                        if budget<=0{break;}
                        let h=sha16(&format!("{}|{}",name,guid));
                        {let mut seen=sh.feed_seen.lock().unwrap_or_else(|e|e.into_inner());
                         if seen.contains(&h){continue;} seen.insert(h);}
                        let text=format!("\n{}: {}. {}\n",name,title,summary);
                        let text=trunc(&text,1500);
                        budget-=text.len() as i64;
                        let bi=turn%sh.brains.len(); turn+=1;
                        let n=learn_text(&sh,bi,text,&format!("feed:{}",name),true);
                        *sh.feed_items.lock().unwrap_or_else(|e|e.into_inner())+=1;
                        *sh.feed_chars.lock().unwrap_or_else(|e|e.into_inner())+=n as u64;
                        println!("[feed] {} -> brain{} items={} total={}",name,bi,
                            *sh.feed_items.lock().unwrap_or_else(|e|e.into_inner()),sh.total_steps());
                    }
                }
                Err(e)=>{sh.feed_errors.lock().unwrap_or_else(|e|e.into_inner()).insert(name.to_string(),e);}
            }
            std::thread::sleep(Duration::from_secs(2));
        }
        for (name,guid,title,summary) in extra_items(&sh){
            if budget<=0{break;}
            let h=sha16(&format!("{}|{}",name,guid));
            {let mut seen=sh.feed_seen.lock().unwrap_or_else(|e|e.into_inner());
             if seen.contains(&h){continue;} seen.insert(h);}
            let text=format!("\n{}: {}. {}\n",name,title,summary);
            let text=trunc(&text,1500);
            budget-=text.len() as i64;
            let bi=turn%sh.brains.len(); turn+=1;
            let n=learn_text(&sh,bi,text,&format!("feed:{}",name),true);
            *sh.feed_items.lock().unwrap_or_else(|e|e.into_inner())+=1;
            *sh.feed_chars.lock().unwrap_or_else(|e|e.into_inner())+=n as u64;
        }
        for (label,url) in CODE_TEXTS{
            if let Ok(text)=fetch_text(&sh,url){
                let h=sha16(&text);
                {let mut seen=sh.feed_seen.lock().unwrap_or_else(|e|e.into_inner());
                 if seen.contains(&h){continue;} seen.insert(h);}
                let bi=turn%sh.brains.len(); turn+=1;
                learn_text(&sh,bi,trunc(&text,20000),
                    &format!("code:{}",label),true);
                println!("[code] {} -> brain{} total={}",label,bi,sh.total_steps());
            }
        }
        *sh.feed_polls.lock().unwrap_or_else(|e|e.into_inner())+=1;
        *sh.feed_last.lock().unwrap_or_else(|e|e.into_inner())=now();
        {let mut seen=sh.feed_seen.lock().unwrap_or_else(|e|e.into_inner());
         if seen.len()>8000{let keep:Vec<String>=seen.iter().cloned().collect();
            *seen=keep.into_iter().rev().take(4000).collect();}}
        std::thread::sleep(Duration::from_secs(poll));
    }
}
fn hf_rows(sh:&Shared,dataset:&str,offset:usize,length:usize)->Result<(String,u64),String>{
    let url=format!("https://datasets-server.huggingface.co/rows?dataset={}&config=default&split=train&offset={}&length={}",
        dataset.replace('/' ,"%2F"),offset,length);
    let txt=fetch_text(sh,&url)?;
    Ok((txt.clone(),json_u64(&txt,"num_rows_total").unwrap_or(0)))
}
const TOPICS:&[&str]=&["greeting a friend","how rain forms","fixing a bicycle tyre",
    "asking directions","what a computer program is","cooking rice well","fractions",
    "Singapore weather","why the moon changes shape","a polite email","football and cricket",
    "planting tomatoes","learning Rust","a good book","electricity for a child",
    "a beach trip","a leaking tap","learning an instrument","gravity","saving money",
    "how ships crossed oceans","vaccines","choosing a phone","stars and planets"];
fn openrouter_teacher(sh:&Shared)->Option<String>{
    let key=env("OPENROUTER_API_KEY","");
    if key.is_empty(){return None;}
    let model=env("TEACHER_MODEL","openrouter/free");
    if model!="openrouter/free" && !model.ends_with(":free"){
        sh.t_errors.lock().unwrap_or_else(|e|e.into_inner()).insert("openrouter".into(),
            format!("refused non-free model {}",model));
        return None;
    }
    let topic=TOPICS[((now()/3600) as usize+shift())%TOPICS.len()];
    let payload=format!("{{\"model\":\"{}\",\"max_tokens\":400,\"temperature\":0.8,\"messages\":[{{\"role\":\"system\",\"content\":\"Write a short natural teaching dialogue, alternating lines starting 'user:' and 'assistant:'. No preamble.\"}},{{\"role\":\"user\",\"content\":\"A dialogue about {}. Six to ten exchanges.\"}}]}}",
        jesc(&model),topic);
    *sh.t_live_calls.lock().unwrap_or_else(|e|e.into_inner())+=1;
    let txt=run_fetch("https://openrouter.ai/api/v1/chat/completions",Some(&payload),
        &[format!("Authorization: Bearer {}",key),"Content-Type: application/json".into()])?;
    field_str(&txt,"content").map(|t|trunc(&t,3000).to_string())
}
fn teacher_learner(sh:Arc<Shared>){
    let every=env_u64("TEACHER_EVERY_SEC",600);
    std::thread::sleep(Duration::from_secs(45));
    let mut turn=shift(); let mut last_live=0u64;
    loop{
        let mut budget=env_u64("TEACHER_CHAR_BUDGET",45000) as i64; // Rust: 10x
        let rows=env_u64("TEACHER_ROWS",20) as usize; // Rust: 10x rows/cycle
        let mut texts:Vec<(String,String)>=Vec::new();
        let off=*sh.t_dolly.lock().unwrap_or_else(|e|e.into_inner());
        match hf_rows(&sh,"databricks/databricks-dolly-15k",off,rows){
            Ok((txt,total))=>{
                *sh.t_dolly.lock().unwrap_or_else(|e|e.into_inner())=(off+rows)%(if total>0{total as usize}else{15011});
                sh.t_errors.lock().unwrap_or_else(|e|e.into_inner()).remove("dolly");
                for chunk in txt.split("\"instruction\"").skip(1){
                    let full=format!("\"instruction\"{}",chunk);
                    if let (Some(q),Some(a))=(json_strs(&full).get(1).cloned(),
                        field_str(&full,"response")){
                        if !q.trim().is_empty()&&!a.trim().is_empty(){
                            texts.push(("teacher:dolly".into(),
                                format!("\nuser: {}\nassistant: {}\n",q.trim(),a.trim())));
                        }
                    }
                }
            }
            Err(e)=>{sh.t_errors.lock().unwrap_or_else(|e|e.into_inner()).insert("dolly".into(),e);}
        }
        let off=*sh.t_oasst.lock().unwrap_or_else(|e|e.into_inner());
        match hf_rows(&sh,"OpenAssistant/oasst1",off,rows*8){
            Ok((txt,total))=>{
                *sh.t_oasst.lock().unwrap_or_else(|e|e.into_inner())=(off+rows*8)%(if total>0{total as usize}else{84437});
                sh.t_errors.lock().unwrap_or_else(|e|e.into_inner()).remove("oasst");
                let mut kept=0;
                for chunk in txt.split("\"text\"").skip(1){
                    if kept>=rows{break;}
                    let full=format!("\"text\"{}",chunk);
                    let lang=field_str(&full,"lang").unwrap_or_default();
                    if lang!="en"{continue;}
                    if let Some(body)=json_strs(&full).get(1){
                        if body.trim().is_empty(){continue;}
                        let role=field_str(&full,"role").unwrap_or_default();
                        let who=if role=="prompter"{"user"}else{"assistant"};
                        texts.push(("teacher:oasst".into(),
                            format!("\n{}: {}\n",who,body.trim())));
                        kept+=1;
                    }
                }
            }
            Err(e)=>{sh.t_errors.lock().unwrap_or_else(|e|e.into_inner()).insert("oasst".into(),e);}
        }
        if now()-last_live>=3600{
            last_live=now();
            if let Some(live)=openrouter_teacher(&sh){
                texts.insert(0,("teacher:openrouter-free".into(),format!("\n{}\n",live)));
                *sh.t_live_items.lock().unwrap_or_else(|e|e.into_inner())+=1;
            }
        }
        for (label,text) in texts{
            if budget<=0{break;}
            let text=trunc(&text,1100);
            budget-=text.len() as i64;
            let bi=turn%sh.brains.len(); turn+=1;
            let n=learn_text(&sh,bi,text,&label,true);
            *sh.t_items.lock().unwrap_or_else(|e|e.into_inner())+=1;
            *sh.t_chars.lock().unwrap_or_else(|e|e.into_inner())+=n as u64;
        }
        *sh.t_cycles.lock().unwrap_or_else(|e|e.into_inner())+=1;
        *sh.t_last.lock().unwrap_or_else(|e|e.into_inner())=now();
        println!("[teacher] items={} total={}",*sh.t_items.lock().unwrap_or_else(|e|e.into_inner()),sh.total_steps());
        std::thread::sleep(Duration::from_secs(every));
    }
}


// --- no-repeat catalogue shards (2026-12-30) ---
// 8 shards: 2 Render services x 4 brains. Render slot is deterministic
// from the hostname, so redeploys resume in the same shard. Render 1
// persists books_read + per-brain catalogue_idx in the GitHub state
// commit; Render 2 has no GitHub token, so on redeploy it reloads
// Render 1's books_read and resumes its own shard from a step-derived
// cursor -- it may re-read part of its shard, never the original 24.
fn render_slot()->usize{
    if env("RENDER_EXTERNAL_HOSTNAME","").contains("v4h3"){1}else{0}
}
fn shard_range(shard:usize,shards:usize,len:usize)->(usize,usize){
    let per=(len+shards-1)/shards;
    let start=(shard*per).min(len);
    (start,(start+per).min(len))
}
fn pick_next(read:&HashSet<u32>,start:usize,end:usize,cursor:usize)->Option<usize>{
    if start>=end{return None;}
    for k in 0..(end-start){
        let idx=start+(cursor-start+k)%(end-start);
        if !read.contains(&BOOKS[idx].0){return Some(idx);}
    }
    None // shard exhausted: caller clears shard read set for a new pass
}
fn book_learner(sh:Arc<Shared>,bi:usize){
    let chunk=(env_u64("LEARN_CHUNK",10) as usize).clamp(1,100); // small chunks: /health must never wait on a 5000-step lock hold
    let shards=2*sh.brains.len();
    let shard=render_slot()*sh.brains.len()+bi;
    let (start,end)=shard_range(shard,shards,BOOKS.len());
    let mut cursor={let b=sh.brains[bi].lock().unwrap_or_else(|e|e.into_inner());
        if b.catalogue_idx>=start as i64 && (b.catalogue_idx as usize)<end{
            b.catalogue_idx as usize
        }else if end>start{
            // fresh/redeployed brain: step-derived cursor inside shard
            start+((b.steps/400000) as usize)%(end-start)
        }else{start}};
    loop{
        let idx={let mut read=sh.books_read.lock().unwrap_or_else(|e|e.into_inner());
            match pick_next(&read,start,end,cursor){
                Some(i)=>i,
                None=>{ // shard exhausted: new pass over this shard only
                    for j in start..end{read.remove(&BOOKS[j].0);}
                    println!("[books] shard {} exhausted, new pass",shard);
                    start
                }}};
        cursor=if idx+1<end{idx+1}else{start};
        let (gid,title)=BOOKS[idx];
        sh.books_read.lock().unwrap_or_else(|e|e.into_inner()).insert(gid);
        let resume_offset={let mut b=sh.brains[bi].lock().unwrap_or_else(|e|e.into_inner());
            let same=b.book_id==gid;
            b.book=title.to_string(); b.source=format!("book:{}",title);
            b.book_id=gid; b.catalogue_idx=idx as i64;
            if same{b.offset}else{0}};
        let text=match fetch_book(&sh,gid){
            Ok(t)=>t, Err(e)=>{println!("fetch failed {} {} ({})",title,gid,e);
                std::thread::sleep(Duration::from_secs(10));continue;}
        };
        let ids:Vec<u8>=text.bytes().map(|c|sym_id(c) as u8).collect();
        let mut pos=if resume_offset>0 && ids.len()>chunk+2{
            resume_offset%(ids.len()-chunk-1)}else{0};
        while pos+chunk<ids.len(){
            // Fair turn among book learners (max 3s wait, then proceed
            // anyway so a fetching brain never stalls the others).
            let k=sh.brains.len(); let wait0=std::time::Instant::now();
            while BOOK_TURN.load(Ordering::SeqCst)%k!=bi
                && wait0.elapsed()<Duration::from_secs(3){
                std::thread::sleep(Duration::from_millis(20));
            }
            {
                let _g=LEARN_LOCK.lock().unwrap_or_else(|e|e.into_inner());
                let mut b=sh.brains[bi].lock().unwrap_or_else(|e|e.into_inner());
                b.learn_ids(&ids[pos..=pos+chunk]);
                b.offset=pos+chunk;
            }
            pos+=chunk;
            BOOK_TURN.store(bi+1,Ordering::SeqCst);
            // Duty cycle outside all locks: leave CPU for HTTP/health
            // on the 0.1-CPU free tier.
            std::thread::sleep(Duration::from_millis(10));
            while sh.feed_active.load(Ordering::SeqCst)>0{
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        sh.brains[bi].lock().unwrap_or_else(|e|e.into_inner()).offset=0;
    }
}
fn committer(sh:Arc<Shared>){
    let every=env_u64("COMMIT_EVERY_SEC",900);
    let mut last=now().saturating_sub(every.saturating_sub(180)); // first commit ~3min; state files build-filter ignored
    loop{
        if now()-last>=every{
            if commit_state(&sh){last=now();}
            else {last=now().saturating_sub(every)+120;} // retry in 2 min
        }
        std::thread::sleep(Duration::from_secs(60));
    }
}
fn peer_pinger(){
    loop{
        for url in PEERS{ let _=run_fetch(url,None,&[]); }
        std::thread::sleep(Duration::from_secs(600));
    }
}
fn feed_names()->Vec<String>{
    let mut v:Vec<String>=FEEDS.iter().map(|f|f.0.to_string()).collect();
    v.extend(["Wikipedia featured","OpenAlex AI papers (CC-BY)",
              "Europe PMC AI papers (CC-BY)"].iter().map(|s|s.to_string()));
    v
}
fn health_json(sh:&Shared)->String{
    let (mut books,mut sources)=(Vec::new(),Vec::new());
    // Monotonic total: cache last-seen per-brain steps so a busy brain
    // never makes the reported total go backwards.
    let mut cache=sh.steps_cache.lock().unwrap_or_else(|e|e.into_inner());
    for (i,b) in sh.brains.iter().enumerate(){
        // /health must answer immediately: never queue behind learning.
        match b.try_lock(){
            Ok(b)=>{if b.steps>cache[i]{cache[i]=b.steps;}
                books.push(format!("\"{}\"",jesc(&b.book)));
                sources.push(format!("\"{}\"",jesc(&b.source)));}
            Err(_)=>{books.push("\"learning\"".into());
                sources.push("\"learning\"".into());}
        }}
    let steps:u64=cache.iter().sum(); drop(cache);
    format!("{{\"ok\":true,\"engine\":\"rust\",\"steps\":{},\"reservoirs\":{},\"quantum\":\"qpair+qborn+qtri+qquad+qquint\",\"dim\":{},\"books\":[{}],\"book_count\":{},\"books_read\":{},\"sources\":[{}],\"feed_items_learned\":{},\"feed_polls\":{},\"feeds\":[{}],\"teacher_items_learned\":{},\"teacher_chars_learned\":{},\"teacher_live_configured\":{},\"teacher\":[\"Dolly-15k dialogue (CC BY-SA-3.0, Hugging Face)\",\"OpenAssistant oasst1 dialogue (Apache-2.0, Hugging Face)\",\"OpenRouter :free live teacher (only if OPENROUTER_API_KEY set)\"],\"uptime_sec\":{},\"token_configured\":{},\"state_path\":\"{}\"}}",
        steps,sh.brains.len(),DIM,books.join(","),BOOKS.len(),sh.books_read.lock().unwrap_or_else(|e|e.into_inner()).len(),sources.join(","),
        *sh.feed_items.lock().unwrap_or_else(|e|e.into_inner()),*sh.feed_polls.lock().unwrap_or_else(|e|e.into_inner()),
        feed_names().iter().map(|f|format!("\"{}\"",f)).collect::<Vec<_>>().join(","),
        *sh.t_items.lock().unwrap_or_else(|e|e.into_inner()),*sh.t_chars.lock().unwrap_or_else(|e|e.into_inner()),
        !env("OPENROUTER_API_KEY","").is_empty(),now()-sh.started,!env("GITHUB_TOKEN","").is_empty(),state_path())
}
fn state_json(sh:&Shared)->String{
    let brains:Vec<String>=sh.brains.iter()
        .map(|b|brain_state_json(&b.lock().unwrap_or_else(|e|e.into_inner()),false)).collect();
    let ferr:Vec<String>=sh.feed_errors.lock().unwrap_or_else(|e|e.into_inner()).iter()
        .map(|(k,v)|format!("\"{}\":\"{}\"",jesc(k),jesc(v))).collect();
    let terr:Vec<String>=sh.t_errors.lock().unwrap_or_else(|e|e.into_inner()).iter()
        .map(|(k,v)|format!("\"{}\":\"{}\"",jesc(k),jesc(v))).collect();
    format!("{{\"reservoirs\":{},\"steps\":{},\"engine\":\"rust\",\"book_count\":{},\"books_read\":{},\"feed\":{{\"feeds\":[{}],\"items_learned\":{},\"chars_learned\":{},\"polls\":{},\"last_poll_unix\":{},\"errors\":{{{}}}}},\"teacher\":{{\"items_learned\":{},\"chars_learned\":{},\"cycles\":{},\"live_calls\":{},\"live_items\":{},\"live_configured\":{},\"dolly_offset\":{},\"oasst_offset\":{},\"last_unix\":{},\"errors\":{{{}}}}},\"brains\":[{}]}}",
        sh.brains.len(),sh.total_steps(),BOOKS.len(),sh.books_read.lock().unwrap_or_else(|e|e.into_inner()).len(),
        feed_names().iter().map(|f|format!("\"{}\"",f)).collect::<Vec<_>>().join(","),
        *sh.feed_items.lock().unwrap_or_else(|e|e.into_inner()),*sh.feed_chars.lock().unwrap_or_else(|e|e.into_inner()),
        *sh.feed_polls.lock().unwrap_or_else(|e|e.into_inner()),*sh.feed_last.lock().unwrap_or_else(|e|e.into_inner()),ferr.join(","),
        *sh.t_items.lock().unwrap_or_else(|e|e.into_inner()),*sh.t_chars.lock().unwrap_or_else(|e|e.into_inner()),
        *sh.t_cycles.lock().unwrap_or_else(|e|e.into_inner()),*sh.t_live_calls.lock().unwrap_or_else(|e|e.into_inner()),
        *sh.t_live_items.lock().unwrap_or_else(|e|e.into_inner()),!env("OPENROUTER_API_KEY","").is_empty(),
        *sh.t_dolly.lock().unwrap_or_else(|e|e.into_inner()),*sh.t_oasst.lock().unwrap_or_else(|e|e.into_inner()),
        *sh.t_last.lock().unwrap_or_else(|e|e.into_inner()),terr.join(","),brains.join(","))
}
fn url_decode(s:&str)->String{
    let b=s.as_bytes(); let mut o=Vec::new(); let mut i=0;
    while i<b.len(){
        match b[i]{b'+'=>o.push(b' '),
            b'%' if i+2<b.len()=>{let h=&s[i+1..i+3];
                o.push(u8::from_str_radix(h,16).unwrap_or(b' '));i+=2;}
            c=>o.push(c)}
        i+=1;
    } String::from_utf8_lossy(&o).into_owned()
}
fn predict_json(sh:&Shared,text:&str,generate:bool)->String{
    // snapshot reservoir state, run, restore (same as Python)
    let mut guards:Vec<_>=sh.brains.iter().map(|b|b.lock().unwrap_or_else(|e|e.into_inner())).collect();
    let saved:Vec<_>=guards.iter().map(|b|(b.zr,b.zi)).collect();
    for b in guards.iter_mut(){ for c in text.bytes(){ b.step(sym_id(c)); } }
    let ensemble=|guards:&Vec<std::sync::MutexGuard<Brain>>|->[f64;NSYM]{
        let mut tot=[0.0;NSYM];
        for b in guards{let mut f=[0.0;DIM];b.features(&mut f);
            let sc=b.scores(&f);
            for i in 0..NSYM{tot[i]+=sc[i]/guards.len() as f64;}}
        tot};
    let sc=ensemble(&guards);
    let mut order:Vec<usize>=(0..NSYM).collect();
    order.sort_by(|&a,&b|sc[b].total_cmp(&sc[a]));
    let top:Vec<String>=order[..5].iter().map(|&s|
        format!("{{\"char\":\"{}\",\"score\":{:.4}}}",jesc(&(ALPHABET[s] as char).to_string()),sc[s]))
        .collect();
    let mut gen=String::new();
    if generate{
        for _ in 0..160{
            let s=ensemble(&guards);
            let nxt=(0..NSYM).max_by(|&a,&b|s[a].total_cmp(&s[b])).unwrap();
            gen.push(ALPHABET[nxt] as char);
            for b in guards.iter_mut(){ b.step(nxt); }
        }
    }
    for (b,(zr,zi)) in guards.iter_mut().zip(saved){ b.zr=zr; b.zi=zi; }
    let steps:u64=guards.iter().map(|b|b.steps).sum();
    format!("{{\"text\":\"{}\",\"next_top5\":[{}],\"generated\":\"{}\",\"steps_learned\":{},\"reservoirs\":{},\"engine\":\"rust\"}}",
        jesc(text),top.join(","),jesc(&gen),steps,guards.len())
}

// Continuous merge (2026-12-30): compact live weights for the webpage.
// The page fetches this every minute and runs these exact brains locally,
// blending their scores with the embedded ridge brain per character, so
// webpage generation reflects current Render learning all day long.
// int8-quantised per brain (scale = max|W|/127), base64, row-major
// NSYM x DIM. Read-only; learning state is untouched.
fn weights_json(sh:&Shared)->String{
    // 45s cache: dim-12640 payload is ~4.7MB and quantising it on
    // 0.1 CPU while learning saturates the box; webpage syncs 60s.
    if let Some((t,cached))=&*sh.weights_cache.lock().unwrap_or_else(|e|e.into_inner()){
        if now().saturating_sub(*t)<45{ return cached.clone(); }
    }
    let brains:Vec<String>=sh.brains.iter().map(|b|{
        let b=b.lock().unwrap_or_else(|e|e.into_inner());
        let max=b.w.iter().fold(0.0f64,|a,&v|a.max(v.abs()));
        let scale=if max>0.0{max/127.0}else{1.0};
        let bytes:Vec<u8>=b.w.iter().map(|&v|{
            let q=(v/scale).round().clamp(-127.0,127.0) as i8; q as u8
        }).collect();
        format!("{{\"seed\":{},\"steps\":{},\"scale\":{:.10},\"w_b64\":\"{}\"}}",
            b.seed,b.steps,scale,b64(&bytes))
    }).collect();
    let out=format!("{{\"steps\":{},\"reservoirs\":{},\"n\":{},\"dim\":{},\"nsym\":{},\"quantum\":\"qpair+qborn+qtri+qquad+qquint\",\"updated_unix\":{},\"brains\":[{}]}}",
        sh.total_steps(),sh.brains.len(),N,DIM,NSYM,now(),brains.join(","));
    *sh.weights_cache.lock().unwrap_or_else(|e|e.into_inner())=Some((now(),out.clone()));
    out
}
fn handle(sh:&Shared,req:&str)->(u16,&'static str,String){
    let path=req.split_whitespace().nth(1).unwrap_or("/");
    let (route,query)=path.split_once('?').unwrap_or((path,""));
    let text=query.split('&').find_map(|kv|kv.strip_prefix("text="))
        .map(url_decode).unwrap_or_else(||"the quick brown fox".into());
    let text=trunc(&text,500);
    match route{
        "/health"=>(200,"application/json",health_json(sh)),
        "/state"=>(200,"application/json",state_json(sh)),
        "/weights"=>(200,"application/json",weights_json(sh)),
        "/predict"=>(200,"application/json",predict_json(sh,text,false)),
        "/generate"=>(200,"application/json",predict_json(sh,text,true)),
        "/"=>{
            let books:Vec<String>=sh.brains.iter()
                .map(|b|{let bk=b.lock().unwrap_or_else(|e|e.into_inner()).book.clone();
                    if bk.is_empty(){"waking".into()}else{bk}}).collect();
            (200,"text/html",format!("<!doctype html><title>Phase Forge — alive on Render (Rust)</title><h1>Phase Forge</h1><p>Phase AI learning licence-clean literature on free CPU, Rust core. GitHub is its memory.</p><p>{} parallel reservoirs · steps learned: {} · reading: {} · <a href='/state'>state</a> · <a href='/predict?text=greetings%20my%20friend'>predict</a> · <a href='/generate?text=the%20quick%20brown%20fox'>generate</a> · <a href='https://simoesctt.github.io/phase-forge/'>webpage</a></p>",
                sh.brains.len(),sh.total_steps(),books.join(", ")))
        }
        _=>(404,"application/json","{\"error\":\"not found\"}".into()),
    }
}
fn bench(n:usize){
    let mut b=Brain::new(0);
    let text=b"the quick brown fox jumps over the lazy dog. hello my friend, how are you today? ";
    let ids:Vec<u8>=(0..n).map(|i|sym_id(text[i%text.len()]) as u8).collect();
    let t=std::time::Instant::now();
    b.learn_ids(&ids);
    let el=t.elapsed().as_secs_f64();
    println!("rust bench: {} steps in {:.3}s = {:.0} steps/sec (acc {:.4})",
        b.steps,el,b.steps as f64/el,b.correct as f64/b.steps.max(1) as f64);
}
fn main(){
    let args:Vec<String>=std::env::args().collect();
    if args.get(1).map(|s|s.as_str())==Some("--bench"){
        bench(args.get(2).and_then(|s|s.parse().ok()).unwrap_or(200000));
        return;
    }
    let k=env_u64("RESERVOIRS",4) as usize;
    let sh=Arc::new(Shared{
        brains:(0..k).map(|i|Mutex::new(Brain::new(i))).collect(),
        books_read:Mutex::new(HashSet::new()), // fresh start 2026-12-30: catalogue from scratch
        feed_seen:Mutex::new(HashSet::new()),feed_items:Mutex::new(0),
        feed_chars:Mutex::new(0),feed_polls:Mutex::new(0),feed_last:Mutex::new(0),
        feed_errors:Mutex::new(HashMap::new()),feed_active:AtomicUsize::new(0),
        t_dolly:Mutex::new(shift()%15011),t_oasst:Mutex::new(shift()%84437),
        t_items:Mutex::new(0),t_chars:Mutex::new(0),t_cycles:Mutex::new(0),
        t_live_calls:Mutex::new(0),t_live_items:Mutex::new(0),t_last:Mutex::new(0),
        t_errors:Mutex::new(HashMap::new()),robots:Mutex::new(HashMap::new()),
        weights_cache:Mutex::new(None),steps_cache:Mutex::new(vec![0;k]),started:now()});
    load_state(&sh);
    for bi in 0..k{let s=sh.clone();
        std::thread::spawn(move||book_learner(s,bi));}
    {let s=sh.clone();std::thread::spawn(move||feed_learner(s));}
    {let s=sh.clone();std::thread::spawn(move||teacher_learner(s));}
    {let s=sh.clone();std::thread::spawn(move||committer(s));}
    std::thread::spawn(peer_pinger);
    let port=env_u64("PORT",10000);
    let listener=TcpListener::bind(("0.0.0.0",port as u16)).expect("bind");
    println!("phase-forge-render (Rust core) on :{}",port);
    for stream in listener.incoming(){
        let Ok(mut stream)=stream else{continue};
        let sh=sh.clone();
        std::thread::spawn(move||{
            let _=stream.set_read_timeout(Some(Duration::from_secs(10)));
            let mut buf=[0u8;8192];
            let n=stream.read(&mut buf).unwrap_or(0);
            let req=String::from_utf8_lossy(&buf[..n]).into_owned();
            let (code,ctype,body)=handle(&sh,&req);
            let resp=format!("HTTP/1.1 {} OK\r\nContent-Type: {}\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                code,ctype,body.len(),body);
            let _=stream.write_all(resp.as_bytes());
        });
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn catalogue_wide_unique_heldout_excluded(){
        assert!(BOOKS.len()>=500);
        let ids:HashSet<u32>=BOOKS.iter().map(|b|b.0).collect();
        assert_eq!(ids.len(),BOOKS.len());
        for held in [121u32,98,730]{assert!(!ids.contains(&held));}
    }
    #[test]
    fn qtuple_dim_and_zero_init_migration(){
        assert_eq!(DIM, 640 + 12*TUPLE_M);
        let mut b = Brain::new(0);
        assert_eq!(b.tri.len(), TUPLE_M);
        for idx in &b.tri { assert!(idx.iter().all(|&i| i < N)); }
        b.step(1);
        let mut f = [0.0; DIM]; b.features(&mut f);
        assert!(f[640..].iter().any(|v| *v != 0.0));
        // old dim-640 row zero-pads losslessly into the new readout
        let old: Vec<f64> = (0..NSYM*640).map(|i| i as f64 * 0.001).collect();
        let row = old.len()/NSYM;
        for r in 0..NSYM{ for c in 0..row.min(DIM){ b.w[r*DIM+c]=old[r*row+c]; } }
        for r in 0..NSYM{
            assert_eq!(b.w[r*DIM+639], old[r*640+639]);
            assert!(b.w[r*DIM+640..(r+1)*DIM].iter().all(|v| *v == 0.0));
        }
    }
    #[test]
    fn shards_partition_catalogue_without_overlap(){
        let mut covered=vec![false;BOOKS.len()];
        for shard in 0..8{
            let (s,e)=shard_range(shard,8,BOOKS.len());
            assert!(s<e);
            for i in s..e{assert!(!covered[i]);covered[i]=true;}
        }
        assert!(covered.iter().all(|c|*c));
    }
    #[test]
    fn pick_next_never_repeats_until_shard_exhausted(){
        let (s,e)=shard_range(0,8,BOOKS.len());
        let mut read:HashSet<u32>=HashSet::new();
        let mut cursor=s; let mut seen=HashSet::new();
        while let Some(idx)=pick_next(&read,s,e,cursor){
            assert!(seen.insert(BOOKS[idx].0));
            read.insert(BOOKS[idx].0);
            cursor=if idx+1<e{idx+1}else{s};
        }
        assert_eq!(seen.len(),e-s);
    }
}

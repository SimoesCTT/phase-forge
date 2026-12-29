#!/usr/bin/env python3
# Copyright © 2026 Americo Simoes (OLYSSIPO / SimoesCTT). All rights reserved.
# Phase Forge Source-Available Licence 1.0 — see LICENSE / COPYRIGHT.md. Not open source.
"""Launcher: exec the Rust learner core if present (2026-12-29).
Python below remains the fallback (PF_PYTHON=1 forces it)."""
import os, sys
_here = os.path.dirname(os.path.abspath(__file__))
_bin = os.path.join(_here, "phase-forge-learner")
if __name__ == "__main__" and os.environ.get("PF_PYTHON") != "1" and os.path.isfile(_bin):
    try:
        os.chmod(_bin, 0o755)
        os.execv(_bin, [_bin])
    except Exception as e:
        print(f"rust learner exec failed, python fallback: {e}", flush=True)
"""Phase Forge on Render — the phase AI, awake on free compute.

Render (free web service) is the body: while awake it continuously
ingests licence-clean text only — public-domain literature and
dialogue plays (Project Gutenberg), RSS/Atom tech+science feeds
(NASA/NIST US-government public domain, PLOS/eLife CC BY, Rust blog
MIT/Apache, Stack Overflow CC BY-SA), and Americo's own repo docs —
learns online (symbol -> phases -> symbol, NLMS readout only, CPU,
AERA Quantum qpair+qborn+qtri+qquad+qquint features: tensor-product pair terms and
Born-rule |z|^2, the measured winner in the Rust bridge),
no GPU, no backprop), and periodically commits its learned state
back to GitHub (SimoesCTT/phase-forge, render/state.json) — GitHub
is its memory. On wake it reloads that state and resumes.

Honest limits: Render free web services sleep after ~15 min without
traffic, so "continuous" means continuous while awake; the GitHub
Actions heartbeat (hourly) is the always-on fallback learner.
Next-character prediction is not language understanding.

Env: PORT (Render sets), GITHUB_TOKEN (optional, secret; enables
state commits), LEARN_CHUNK, COMMIT_EVERY_SEC.
Stdlib only. No spending, no API keys required to learn.

Distillation teacher (2026-12-29): a teacher feeds dialogue all day.
No-key default: licence-clean dialogue corpora streamed from the
Hugging Face datasets-server (Dolly-15k CC BY-SA-3.0, OpenAssistant
oasst1 Apache-2.0) — conversation shape, user:/assistant: turns.
Optional live teacher: OPENROUTER_API_KEY (free account, no card)
calls ONLY a `:free` model / the openrouter/free router, hourly per
instance (<=48/day across both Renders, under the 50/day free cap);
paid model ids are refused in code, 402/429 just backs off.
Hugging Face hosted inference is deliberately NOT used: free
accounts no longer get inference credits there, so it would bill.
Honest scope: text-level distillation (teacher words), not logits
or weights; the student still learns by phase prediction.
"""
import base64, hashlib, html, json, math, os, re, threading, time, urllib.request
import xml.etree.ElementTree as ET
from urllib.parse import urlparse as _urlparse
from urllib.robotparser import RobotFileParser
from operator import mul
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ALPHABET = " abcdefghijklmnopqrstuvwxyz0123456789.,;:!?'-()/\n\"_=#*+<>[]{}|&%$@\\`~^"
NSYM = len(ALPHABET)
N = 128            # oscillators per reservoir
K = int(os.environ.get("RESERVOIRS","4"))  # parallel reservoirs/books
ALPHA = 2.0        # symbol injection strength (bridge winner)
DECAY_SCALE = 0.75
COUPLING = 0.16
LR = 0.05          # NLMS step
# Diet catalogue (2026-12-30): 600 Project Gutenberg public-domain
# English fiction/drama titles from Gutenberg's pg_catalog.csv
# (Language=en, fiction/drama subjects, authors died <=1930,
# duplicates removed). Original 24 appended last, seeded as read.
# Held-out benchmark books (121/98/730) excluded. Mirror of the Rust
# learner catalogue in render/learner/src/main.rs -- keep in sync.
BOOKS = [
    (15, "Moby-Dick; or, The Whale"), (55, "The Wonderful Wizard of Oz"),
    (108, "The Return of Sherlock Holmes"), (128, "The Arabian Nights Entertainments"),
    (141, "Mansfield Park"), (165, "McTeague: A Story of San Francisco"),
    (208, "Daisy Miller: A Study"), (225, "At the Back of the North Wind"),
    (286, "Laddie: A True Blue Story"), (310, "Before Adam"),
    (332, "The Burial of the Guns"), (358, "The Scarlet Car"),
    (380, "Weir of Hermiston: An Unfinished Romance"), (420, "Dorothy and the Wizard in Oz"),
    (432, "The Ambassadors"), (459, "The White People"),
    (484, "Poor and Proud; Or, The Fortunes of Katy Redburn: A Story for Young Folks"), (506, "The Shuttle"),
    (520, "The Life and Adventures of Santa Claus"), (537, "Tales of Terror and Mystery"),
    (580, "The Pickwick Papers"), (638, "An Outcast of the Islands"),
    (647, "The Dynamiter"), (696, "The Castle of Otranto"),
    (708, "The Princess and the Goblin"), (726, "A Psychological Counter-Current in Recent Fiction"),
    (773, "Lord Arthur Savile's Crime; The Portrait of Mr. W.H., and Other Stories"), (790, "Lady Windermere's Fan"),
    (821, "Dombey and Son"), (850, "Tom Grogan"),
    (869, "The Soul of Nicholas Snyders; Or, The Miser of Zandam"), (882, "Sketches by Boz, Illustrative of Every-Day Life and Every-Day People"),
    (903, "The White Company"), (928, "Alice's Adventures in Wonderland HTML Edition"),
    (959, "The Lost Princess of Oz"), (976, "Tanglewood Tales"),
    (1026, "The Diary of a Nobody"), (1044, "Extract from Captain Stormfield's Visit to Heaven"),
    (1064, "The Masque of the Red Death"), (1083, "The Arrow of Gold: A Story Between Two Notes"),
    (1107, "The Taming of the Shrew"), (1116, "The Merry Wives of Windsor"),
    (1127, "Othello"), (1144, "In the Cage"),
    (1173, "The Economist"), (1195, "Glasses"),
    (1210, "Kwaidan: Stories and Studies of Strange Things"), (1240, "The Playboy of the Western World: A Comedy in Three Acts"),
    (1289, "Three Ghost Stories"), (1312, "Selected Stories of Bret Harte"),
    (1352, "An Old Maid"), (1374, "Vendetta"),
    (1394, "The Holly-Tree"), (1413, "Tom Tiddler's Ground"),
    (1424, "Castle Rackrent"), (1433, "The Red Inn"),
    (1449, "The Valley of the Moon"), (1463, "The Private Papers of Henry Ryecroft"),
    (1476, "Chance: A Tale in Two Parts"), (1489, "The New McGuffey First Reader"),
    (1547, "Sir Thomas More"), (1571, "Critias"),
    (1596, "Smoke Bellew"), (1621, "Miss or Mrs.?"),
    (1628, "My Lady's Money"), (1649, "Ferragus, Chief of the Dévorants"),
    (1668, "The Tapestried Chamber, and Death of the Laird's Jock"), (1686, "The Secret of the Night"),
    (1715, "Eugenie Grandet"), (1742, "Miss Civilization: A Comedy in One Act"),
    (1757, "The Cruise of the Dolphin"), (1764, "Billy and the Big Stick"),
    (1812, "A Prince of Bohemia"), (1821, "A Charmed Life"),
    (1829, "Mae Madden"), (1867, "The Diary of a Goose Girl"),
    (1899, "The Village Rector"), (1917, "The Queen of Hearts"),
    (1941, "Letters of Two Brides"), (1967, "The Brotherhood of Consolation"),
    (1993, "Told After Supper"), (2037, "Novel Notes"),
    (2079, "From the Memoirs of a Minister of France"), (2129, "Murad the Unlucky, and Other Tales"),
    (2166, "King Solomon's Mines"), (2185, "Maruja"),
    (2271, "He Fell in Love with His Wife"), (2283, "The Lost Road"),
    (2315, "The Flag-Raising"), (2343, "The Adventure of Wisteria Lodge"),
    (2350, "His last bow"), (2366, "The Beldonald Holbein"),
    (2400, "Vikram and the Vampire: Classic Hindu Tales of Adventure, Magic, and Romance"), (2429, "Lost Face"),
    (2451, "Caught in the Net"), (2486, "Queer Little Folks"),
    (2508, "Stories in Light and Shadow"), (2524, "My Lady Ludlow"),
    (2536, "Amphitryon"), (2550, "Tales of Trail and Town"),
    (2574, "On the Frontier"), (2601, "Heartsease; Or, The Brother's Wife"),
    (2648, "George Cruikshank"), (2692, "A Protegee of Jack Hamlin's, and Other Stories"),
    (2705, "Sally Dows"), (2717, "Nona Vincent"),
    (2727, "Allan's Wife"), (2744, "Mary Stuart Celebrated Crimes"),
    (2750, "Joan of Naples Celebrated Crimes"), (2758, "Marquise De Ganges Celebrated Crimes"),
    (2777, "Cabbages and Kings"), (2795, "Bob, Son of Battle"),
    (2830, "Reginald"), (2855, "Elissa; Or, The Doom of Zimbabwe"),
    (2865, "Otto of the Silver Hand"), (2992, "The Middle-Class Gentleman"),
    (3027, "The Orange Fairy Book"), (3048, "The Little Duke: Richard the Fearless"),
    (3090, "Complete Original Short Stories of Guy De Maupassant"), (3105, "That Fortune"),
    (3155, "She"), (3179, "The American Claimant"),
    (3189, "Sketches New and Old"), (3268, "The Mysteries of Udolpho"),
    (3324, "A Rebellious Heroine"), (3374, "The Entire March Family Trilogy"),
    (3404, "April Hopes"), (3465, "Under Two Flags"),
    (3499, "Jo's Boys"), (3619, "Cousin Maude"),
    (3655, "The Parent's Assistant; Or, Stories for Children"), (3696, "The Prince and the Page: A Story of the Last Crusade"),
    (3712, "The Chateau of Prince Polignac"), (3719, "The Mistletoe Bough"),
    (3770, "A Second Book of Operas"), (3802, "The Lerouge Case"),
    (3818, "By Reef and Palm"), (3922, "The Red Lily — Complete"),
    (3953, "Cinq-Mars"), (3995, "Madame Chrysantheme — Complete"),
    (4032, "Atlantis: The Antedeluvian World"), (4070, "The Master Builder"),
    (4216, "Touch and Go: A Play in Three Acts"), (4246, "Beulah"),
    (4268, "Cousin Phillis"), (4281, "Helen's Babies"),
    (4299, "The Whirlpool"), (4308, "The Town Traveller"),
    (4347, "My Young Alcides: A Faded Photograph"), (4379, "The Fortunate Youth"),
    (4398, "The Tides of Barnegat"), (4460, "Beauchamp's Career — Complete"),
    (4492, "Farina"), (4516, "Peter: A Novel of Which He is Not the Hero"),
    (4558, "Barry Lyndon"), (4591, "After a shadow, and other stories"),
    (4599, "The Small House at Allington"), (4617, "Woman's Trials; Or, Tales and Sketches from the Life around Us"),
    (4625, "Lizzy Glenn; Or, The Trials of a Seamstress"), (4631, "The Hand but Not the Heart; Or, The Life-Trials of Jessie Loring"),
    (4661, "Madame Aubin"), (4680, "Manuel Pereira; Or, The Sovereign Rule of South Carolina"),
    (4707, "The Valley of Silent Men: A Story of the Three River Country"), (4743, "The Country Beyond: A Romance of the Wilderness"),
    (4763, "The Game of Logic"), (4796, "Jack Tier; Or, The Florida Reef"),
    (4926, "The Age of Chivalry"), (4954, "Laicus; Or, the Experiences of a Layman in a Country Parish."),
    (4989, "A Sweet Girl Graduate"), (5051, "The Morals of Marcus Ordeyne : a Novel"),
    (5100, "Alaeddin and the Enchanted Lamp"), (5141, "What Katy Did at School"),
    (5169, "Hardscrabble; or, the fall of Chicago: a tale of Indian warfare"), (5227, "Sant' Ilario"),
    (5256, "The History of the Life of the Late Mr. Jonathan Wild the Great"), (5306, "Down the Ravine"),
    (5339, "Peter Schlemihl"), (5435, "The Stillwater Tragedy"),
    (5589, "The Elixir"), (5618, "Six Plays"),
    (5651, "Dreams and Dream Stories"), (5680, "Heroic Romances of Ireland, Translated into English Prose and Verse — Complete"),
    (5744, "The Fat and the Thin"), (5770, "The Rover Boys in the Jungle; Or, Stirring Adventures in Africa"),
    (5834, "Bimbi: Stories for Children"), (5871, "Green Fancy"),
    (5898, "Jess"), (5972, "A Fascinating Traitor: An Anglo-Indian Story"),
    (5990, "Rosamond, or, the Youthful Error: A Tale of Riverside; And Other Stories"), (6013, "Viola Gwyn"),
    (6043, "The Spanish Tragedie"), (6059, "Confession; Or, The Blind Heart. A Domestic Story"),
    (6082, "Our Pilots in the Air"), (6102, "From Jest to Earnest"),
    (6168, "Fifty Famous People: A Book of Short Stories"), (6364, "Warlock o' Glenwarlock: A Homely Romance"),
    (6376, "Self-Raised; Or, From the Depths"), (6436, "Castle Nowhere"),
    (6455, "The Little Lady of the Big House"), (6490, "The Betrothed"),
    (6571, "The Queen Pedauque"), (6650, "Immensee"),
    (6680, "The Bores: A Comedy in Three Acts"), (6731, "The Duenna: A Comic Opera"),
    (6757, "Fanny, the Flower-Girl; or, Honesty Rewarded. To Which are Added Other Tales"), (6784, "Love and Intrigue: A Tragedy"),
    (6801, "Beverly of Graustark"), (6850, "Esther : a book for girls"),
    (6905, "The Boy Aviators in Africa; Or, an Aerial Ivory Trail"), (6936, "Robinson Crusoe — in Words of One Syllable"),
    (7005, "The Antiquary — Complete"), (7062, "A Daughter of Fife"),
    (7085, "Fanshawe"), (7102, "Adventures of Huckleberry Finn, Chapters 11 to 15"),
    (7114, "Une Vie, a Piece of String and Other Stories"), (7165, "The Legends of Saint Patrick"),
    (7241, "Fables of La Fontaine — a New Edition, with Notes"), (7311, "The Leatherwood God"),
    (7359, "Indian Summer"), (7410, "The Minister's Charge; Or, The Apprenticeship of Lemuel Barker"),
    (7447, "The Rising of the Court"), (7487, "Count Alarcos; a Tragedy"),
    (7529, "The Reverberator"), (7671, "What Will He Do with It? — Complete"),
    (7761, "Falkland, Complete"), (7823, "The Attaché; or, Sam Slick in England — Complete"),
    (7835, "Lothair"), (7866, "An Ambitious Man"),
    (7891, "The Dead Alive"), (7929, "Parisians in the Country"),
    (7986, "Plays by Anton Chekhov, Second Series"), (8079, "Pamela Giraud: A Play in Five Acts"),
    (8128, "In Ghostly Japan"), (8188, "The Mysterious Key and What It Opened"),
    (8374, "Alton Locke, Tailor and Poet: An Autobiography"), (8404, "Jane Talbot"),
    (8443, "The Mysteries of Montreal: Being Recollections of a Female Physician"), (8491, "Chronicle of the Cid"),
    (8564, "Life and Travels of Mungo Park"), (8604, "The House of Atreus; Being the Agamemnon, the Libation bearers, and the Furies"),
    (8659, "Sabbath in Puritan New England"), (8681, "The Face and the Mask"),
    (8732, "Through the Fray: A Tale of the Luddite Riots"), (8873, "The Isle of Unrest"),
    (8883, "A Love Story"), (8914, "England, My England"),
    (8944, "The Elect Lady"), (9070, "The Imaginary Invalid"),
    (9102, "Run to Earth: A Novel"), (9176, "Queen Mary; and, Harold"),
    (9192, "The Channings: A Story"), (9205, "Sights from a Steeple (From \"Twice Told Tales\")"),
    (9211, "The Sister Years (From \"Twice Told Tales\")"), (9218, "Footprints on the Sea-Shore (From \"Twice Told Tales\")"),
    (9225, "Monsieur du Miroir (From \"Mosses from an Old Manse\")"), (9231, "Earth's Holocaust (From \"Mosses from an Old Manse\")"),
    (9239, "Old News (From: \"The Snow Image and Other Twice-Told Tales\")"), (9258, "The Miraculous Pitcher (From: \"A Wonder-Book for Girls and Boys\")"),
    (9305, "One Day's Courtship, and The Heralds of Fame"), (9329, "The Widow O'Callaghan's Boys"),
    (9387, "Theresa Marchmont, or, the Maid of Honour: A Tale"), (9475, "The Lovels of Arden"),
    (9499, "The Dream"), (9616, "Ramuntcho"),
    (9763, "Alice, or the Mysteries — Book 01"), (9770, "Alice, or the Mysteries — Book 08"),
    (9788, "Ned Myers, or, a Life Before the Mast"), (9838, "Strong Hearts"),
    (9968, "The Young Woodsman; Or, Life in the Forests of Canada"), (10009, "Wild Northern Scenes; Or, Sporting Adventures with the Rifle and the Rod"),
    (10087, "Old Lady Number 31"), (10123, "Aunt Jane's Nieces"),
    (10234, "Old Creole Days: A Story of Creole Life"), (10340, "Dab Kinzer: A Story of a Growing Boy"),
    (10368, "The Vizier of the Two-Horned Alexander"), (10433, "A Flock of Girls and Boys"),
    (10519, "Mercy Philbrick's Choice"), (10606, "Hamlet A Study with the Text of the Folio of 1623"),
    (10737, "Book about Animals"), (10778, "The Prose Marmion: A Tale of the Scottish Border"),
    (10865, "Play-Making: A Manual of Craftsmanship"), (10926, "Saxe Holm's Stories First Series"),
    (11007, "Jemmy Stubbins, or the Nailer Boy Illustrations of the Law of Kindness"), (11058, "Jack Archer: A Tale of the Crimea"),
    (11111, "Only an Irish Boy; Or, Andy Burke's Fortunes"), (11144, "Somewhere in France"),
    (11257, "Little Folks Astray"), (11346, "The Saint's Tragedy"),
    (11470, "His big opportunity"), (11603, "The House of Cobwebs and Other Stories"),
    (11661, "The Piper: A Play in Four Acts"), (11723, "Among the Trees at Elmridge"),
    (11913, "Mr. Meeson's Will"), (12016, "The Merchant of Berlin: An Historical Novel"),
    (12047, "Legends of the Madonna as Represented in the Fine Arts"), (12141, "The Spanish Curate: A Comedy"),
    (12191, "The Red Axe"), (12224, "We Girls: a Home Story"),
    (12304, "Nancy: A Novel"), (12352, "Iola Leroy; Or, Shadows Uplifted"),
    (12386, "Samantha at the St. Louis Exposition"), (12442, "In the Days of My Youth: A Novel"),
    (12555, "The tragedy of the Korosko"), (12609, "Back to the Woods: The Story of a Fall from Grace"),
    (12680, "Children of the Ghetto: A Study of a Peculiar People"), (12734, "The Young Engineers in Colorado; Or, At Railroad Building in Earnest"),
    (12793, "Cobwebs from an Empty Skull"), (12850, "A Philological Essay Concerning the Pygmies of the Ancients"),
    (12952, "Four Boy Hunters; Or, The Outing of the Gun Club"), (13032, "The Book of Noodles Stories of Simpletons; or, Fools and Their Follies"),
    (13191, "The Cross of Berny; Or, Irene's Lovers"), (13276, "The Mission"),
    (13340, "Mr. Isaacs, A Tale of Modern India"), (13438, "A King's Comrade: A Story of Old Hereford"),
    (13483, "The Drama"), (13554, "Aftermath Part second of \"A Kentucky Cardinal\""),
    (13679, "Andrew the Glad"), (13801, "Harvest"),
    (13879, "The Death of Balder"), (13932, "Whosoever Shall Offend"),
    (14051, "The End of the World: A Love Story"), (14195, "The Haunted and the Haunters; Or, The House and the Brain"),
    (14246, "Mercadet: A Comedy in Three Acts"), (14368, "Hebraic Literature; Translations from the Talmud, Midrashim and Kabbala"),
    (14414, "Lancashire Idylls (1898)"), (14454, "The Doctor's Dilemma"),
    (14548, "The Laws of Candy Beaumont & Fletcher's Works (3 of 10)"), (14610, "Miss Elliot's Girls: Stories of Beasts, Birds, and Butterflies"),
    (14654, "A Daughter of the Snows"), (14682, "My Friend Prospero"),
    (14762, "Now or Never; Or, The Adventures of Bobby Bright: A Story for Young Folks"), (14844, "The Taming of Red Butte Western"),
    (14876, "The Forest Runners: A Story of the Great War Trail in Early Kentucky"), (14903, "The Knights of the White Shield Up-the-Ladder Club Series, Round One Play"),
    (14967, "A Gentleman Vagabond and Some Others"), (15067, "The Cathedral"),
    (15123, "David Lockwin—The People's Idol"), (15183, "The Tragedy of the Chain Pier Everyday Life Library No. 3"),
    (15247, "John Henry Smith: A humorous romance of outdoor life"), (15321, "Tracy Park: A Novel"),
    (15383, "The Photoplay: A Psychological Study"), (15465, "Parisian Points of View"),
    (15538, "Hetty Gray;"), (15585, "Humorous Masterpieces from American Literature"),
    (15621, "The Story of Jack and the Giants"), (15727, "Gritli's Children"),
    (15792, "Folk lore"), (15852, "The Texan Star: The Story of a Great Fight for Liberty"),
    (15875, "The Unseen Bridegroom; Or, Wedded For a Week"), (15920, "Outward Bound Or, Young America Afloat: A Story of Travel and Adventure"),
    (15985, "Deephaven and Selected Stories & Sketches"), (16050, "The Gold Hunters' Adventures; Or, Life in Australia"),
    (16094, "For Woman's Love"), (16129, "In Luck at Last"),
    (16205, "The Physiology of Marriage, Complete"), (16222, "Winter Evening Tales"),
    (16257, "The Turtles of Tasman"), (16310, "Cinderella, and Other Stories"),
    (16366, "The Workingman's Paradise: An Australian Labour Novel"), (16408, "The Grey Wig: Stories and Novelettes"),
    (16476, "The Rover Boys on Land and Sea: The Crusoes of Seven Islands"), (16608, "Bruvver Jim's Baby"),
    (16682, "Adrien Leroy"), (16861, "The Wedge of Gold"),
    (16918, "Hills of the Shatemuc"), (17006, "Two Christmas Celebrations"),
    (17084, "Guy Livingstone; or, 'Thorough'"), (17168, "The Queen of the Pirate Isle"),
    (17200, "Angel Agnes The Heroine of the Yellow Fever Plague in Shreveport"), (17349, "Frank among the Rancheros"),
    (17428, "Pembroke: A Novel"), (17496, "Elsie at Home"),
    (17566, "The Shoulders of Atlas: A Novel"), (17618, "Jethou; or, Crusoe Life in the Channel Isles"),
    (17669, "The Three Brides, Love in a Cottage, and Other Tales"), (17780, "Scenes of Clerical Life"),
    (17854, "The Sport of the Gods"), (17891, "Evelina's Garden"),
    (17964, "Olympian Nights"), (18057, "Flower of the Dusk"),
    (18110, "The Bridal March; One Day"), (18181, "The Path of Duty, and Other Stories"),
    (18310, "The Delight Makers"), (18399, "The Shipwreck A Story for the Young"),
    (18459, "Hypnerotomachia: The Strife of Loue in a Dreame"), (18549, "The Von Toodleburgs; Or, The History of a Very Distinguished Family"),
    (18604, "The Ice-Maiden: and Other Tales."), (18674, "A Chinese Wonder Book"),
    (18701, "Choice Readings for the Home Circle"), (18756, "The Heart's Kingdom"),
    (18810, "Alec Forbes of Howglen"), (18859, "Cross Purposes and The Shadows"),
    (18896, "Faith Gartney's Girlhood"), (18990, "Billy Whiskers' Adventures"),
    (19025, "A Sweet Little Maid"), (19122, "Love Instigated: The Story of a Carved Ivory Umbrella Handle"),
    (19196, "Homeburg Memories"), (19303, "Raftmates: A Story of the Great River"),
    (19401, "The Plunderer"), (19472, "Branded"),
    (19593, "The Third Violet"), (19702, "The Rector of St. Mark's"),
    (19754, "Debit and Credit Translated from the German of Gustav Freytag"), (19802, "Cobwebs and Cables"),
    (19896, "Queer Stories for Boys and Girls"), (19981, "Doctor Luke of the Labrador"),
    (20031, "A Final Reckoning: A Tale of Bush Life in Australia"), (20081, "A Houseful of Girls"),
    (20180, "Mr. Kris Kringle: A Christmas Tale"), (20257, "A Political Romance"),
    (20323, "That Stick"), (20399, "Kate Carnegie and Those Ministers"),
    (20438, "Moriah's Mourning and Other Half-Hour Sketches"), (20524, "Culm Rock The Story of a Year: What it Brought and What it Taught"),
    (20561, "Little Ferns For Fanny's Little Friends"), (20693, "The Jungle Baby"),
    (20741, "The Adventures of a Dog, and a Good Dog Too"), (20789, "The Grammar School Boys Snowbound; or, Dick & Co. at Winter Sports"),
    (20868, "Cat and Dog; Or, Memoirs of Puss and the Captain"), (20984, "Prudy Keeping House"),
    (21042, "Roger Ingleton, Minor"), (21060, "The Congo Rovers: A Story of the Slave Squadron"),
    (21071, "The Rover's Secret: A Tale of the Pirate Cays and Lagoons of Cuba"), (21109, "Big Game: A Story for Girls"),
    (21127, "The Mystics: A Novel"), (21223, "The Carbonels"),
    (21234, "The Gold that Glitters The Mistakes of Jenny Lavender"), (21270, "Five Hundred Dollars; or, Jacob Marlowe's Secret"),
    (21311, "Gil the Gunner: The Youngest Officer in the East"), (21329, "The Nabob, Vol. 2 (of 2)"),
    (21360, "Old Gold: The Cruise of the \"Jason\" Brig"), (21371, "Our Soldier Boy"),
    (21388, "Exiled for the Faith: A Tale of the Huguenot Persecution"), (21431, "Mary Powell & Deborah's Diary"),
    (21456, "The Cruise of the \"Dainty\"; Or, Rovings in the Pacific"), (21476, "Salt Water: The Sea Life and Adventures of Neil D'Arcy the Midshipman"),
    (21490, "The two supercargoes"), (21543, "French Pathfinders in North America"),
    (21580, "The Pirate"), (21640, "A Bid for Fortune; Or, Dr. Nikola's Vendetta"),
    (21698, "Rivers of Ice"), (21712, "The Young Fur Traders"),
    (21727, "Digging for Gold: Adventures in California"), (21745, "The Life of a Ship"),
    (21756, "Philosopher Jack"), (21789, "A Discourse of Life and Death, by Mornay; and Antonius by Garnier"),
    (21823, "The Butterfly's Ball and the Grasshopper's Feast"), (21868, "French and Oriental Love in a Harem"),
    (21913, "The Talking Leaves: An Indian Story"), (21937, "Modern Icelandic Plays Eyvind of the Hills; The Hraun Farm"),
    (21973, "Anecdotes of the Habits and Instinct of Animals"), (22004, "The Genius"),
    (22083, "Myths and Legends of the Great Plains"), (22188, "The Comedies of Terence Literally Translated into English Prose, with Notes"),
    (22232, "The Carved Cupboard"), (22272, "Young Mr. Barter's Repentance From \"Schwartz\" by David Christie Murray"),
    (22291, "Odd"), (22334, "In Kings' Byways"),
    (22406, "The Little People of the Snow"), (22496, "The Settlers in Canada"),
    (22654, "The Doctor of Pimlico: Being the Disclosure of a Great Crime"), (22701, "The Blindman's World 1898"),
    (22707, "Potts's Painless Cure 1898"), (22714, "Deserted 1898"),
    (22757, "Debts of Honor"), (22839, "Jesse Cliffe"),
    (22845, "The Beauty Of The Village"), (22972, "Rollo in Holland"),
    (23005, "Eli First published in the \"Century Magazine\""), (23016, "P'laski's Tunament 1891"),
    (23049, "Old Jack"), (23062, "The Broken Cup"),
    (23074, "A Voyage round the World A book for boys"), (23120, "The King's Daughters"),
    (23140, "The Death Shot: A Story Retold"), (23167, "The Man in the Reservoir"),
    (23177, "The Inmate Of The Dungeon 1894"), (23188, "Michael Penguyne; Or, Fisher Life on the Cornish Coast"),
    (23229, "For Love of the King: A Burmese Masque"), (23252, "The Indian On The Trail From \"Mackinac And Lake Stories\", 1899"),
    (23266, "Janet's Love and Service"), (23275, "The Peasant and the Prince"),
    (23327, "Lodusky"), (23356, "A Struggle For Life"),
    (23362, "Mademoiselle Olympe Zabriski"), (23378, "Tales of the Sea, and of Our Jack Tars"),
    (23447, "Uncle Sam's Boys in the Philippines; or, Following the Flag against the Moros"), (23497, "Through Forest and Stream: The Quest of the Quetzal"),
    (23510, "The Sheriffs Bluff 1908"), (23521, "The Sleeping Beauty Picture Book"),
    (23550, "Una of the hill country 1911"), (23557, "The Crucial Moment 1911"),
    (23619, "The Royal Picture Alphabet"), (23633, "His \"day in court\" 1895"),
    (23678, "Tales of Fantasy and Fact"), (23699, "Abijah's Bubble"),
    (23744, "Ahead of the Army"), (23789, "Cruel as the grave"),
    (23807, "The Uncle of an Angel 1891"), (23832, "Summerfield or, Life on a Farm"),
    (23987, "The Torch Bearer: A Camp Fire Girls' Story"), (24024, "Ups and Downs in the Life of a Distressed Gentleman"),
    (24097, "The Story of Red Feather: A Tale of the American Frontier"), (24182, "Rollo in London"),
    (24353, "Wired Love: A Romance of Dots and Dashes"), (24421, "The Story of Gunnlaug the Worm-Tongue and Raven the Skald 1875"),
    (24520, "Harbor Tales Down North With an Appreciation by Wilfred T. Grenfell, M.D."), (24584, "Man Overboard!"),
    (24632, "The Fifth Form at Saint Dominic's: A School Story"), (24716, "The heart of Happy Hollow"),
    (24761, "The Rivals: A Comedy"), (24807, "A Memory of the Southern Seas 1904"),
    (24837, "The Trader's Wife 1901"), (24909, "The Golden Magnet"),
    (24999, "The Strange Adventure of James Shervinton 1902"), (25053, "The Temptation of St. Antony; Or, A Revelation of the Soul"),
    (25107, "Sarréo 1901"), (25163, "At Good Old Siwash"),
    (25206, "Rollo's Philosophy. [Air]"), (25356, "Aunt Madge's Story"),
    (25432, "The Baby's Bouquet: A Fresh Bunch of Rhymes and Tunes"), (25466, "Little Bobtail; or, The Wreck of the Penobscot."),
    (25487, "Peck's Bad Boy and His Pa 1883"), (25510, "Betty Vivian: A Story of Haddo Court School"),
    (25555, "Fairy Tales of the Slav Peasants and Herdsmen"), (25596, "The Keepers of the Trail: A Story of the Great Woods"),
    (25719, "The Privateer's-Man, One hundred Years Ago"), (25768, "Tartarin on the Alps"),
    (25836, "Young Hilda at the Wars"), (25870, "A World of Girls: The Story of a School"),
    (25948, "Fifty-Two Stories For Girls"), (25993, "With Cochrane the Dauntless"),
    (26024, "Marge Askinforit"), (26135, "Love at Paddington"),
    (26182, "The Rover Boys on the Plains; Or, The Mystery of Red Rock Ranch"), (26218, "The Young Oarsmen of Lakeview"),
    (26281, "Happy-Thought Hall"), (26389, "Dorothy on a Ranch"),
    (26451, "A Stable for Nightmares; or, Weird Tales"), (26539, "The Rover Boys at Big Horn Ranch; Or, The Cowboys' Double Round-Up"),
    (26657, "The Motor Pirate"), (26755, "Cornwall's Wonderland"),
    (26885, "The Looking-Glass for the Mind; or, Intellectual Mirror"), (26987, "The Brown Mouse"),
    (27086, "The Dodge Club; Or, Italy in MDCCCLIX"), (27202, "Wagner, the Wehr-Wolf"),
    (27321, "Fairy Book"), (27400, "The Martian: A Novel"),
    (27550, "The Mother"), (27678, "Nine Little Goslings"),
    (27712, "Sir Harry Hotspur of Humblethwaite"), (27786, "The Rough Road"),
    (27906, "The Voyage of the Aurora"), (27935, "Under Fire: A Tale of New England Village Life"),
    (27983, "The Orphans of Glen Elder"), (28033, "The Wild Huntress: Love in the Wilderness"),
    (28149, "Her Ladyship's Elephant"), (28237, "A Vanished Hand"),
    (28331, "The Young Ranchers; Or, Fighting the Sioux"), (28435, "The Cryptogram: A Novel"),
    (28493, "Baby Nightcaps"), (28565, "Good Luck"),
    (28637, "The Marriage of Elinor"), (28671, "The Adventures of a Bear, and a Great Bear Too"),
    (28716, "Little Mittens for The Little Darlings Being the Second Book of the Series"), (28776, "Stuyvesant: A Franconia Story"),
    (28856, "Donald and Dorothy"), (28966, "A Dear Little Girl at School"),
    (29042, "A Tangled Tale"), (29130, "Billy Topsail & Company: A Story for Boys"),
    (29297, "Among the Brigands"), (29413, "The Voyages and Adventures of Captain Hatteras"),
    (29616, "Two Arrows: A Story of Red and White"), (29743, "The Missionary"),
    (29824, "Diana"), (29868, "Love and Lucy"),
    (1342, "Pride and Prejudice"), (84, "Frankenstein"),
    (11, "Alice's Adventures in Wonderland"), (1661, "Sherlock Holmes"),
    (1400, "Great Expectations"), (2701, "Moby Dick"),
    (2814, "Dubliners"), (219, "Heart of Darkness"),
    (158, "Emma"), (161, "Sense and Sensibility"),
    (105, "Persuasion"), (1260, "Jane Eyre"),
    (768, "Wuthering Heights"), (345, "Dracula"),
    (174, "The Picture of Dorian Gray"), (35, "The Time Machine"),
    (36, "The War of the Worlds"), (74, "Tom Sawyer"),
    (514, "Little Women"), (120, "Treasure Island"),
    (12, "Through the Looking-Glass"), (844, "The Importance of Being Earnest (play)"),
    (3825, "Pygmalion (play)"), (1513, "Romeo and Juliet (play)"),
]
ORIGINAL_BOOKS = 24
BOOKS_READ = {gid for gid, _ in BOOKS[-ORIGINAL_BOOKS:]}
# Licence-clean continuous feeds only. Excluded on purpose: arXiv
# (per-paper licences vary), Hacker News / commercial news (copyrighted),
# CC-NC dialogue datasets. Attribution for CC sources is in render/README.
FEEDS = [  # (name, url, licence)
    ("NASA Science", "https://science.nasa.gov/feed/", "US gov public domain"),
    ("NASA Technology", "https://www.nasa.gov/technology/feed/", "US gov public domain"),
    ("NIST News", "https://www.nist.gov/news-events/news/rss.xml", "US gov public domain"),
    ("NIST Information Technology", "https://www.nist.gov/news-events/information%20technology/rss.xml", "US gov public domain"),
    ("PLOS ONE", "https://journals.plos.org/plosone/feed/atom", "CC BY"),
    ("PLOS Computational Biology", "https://journals.plos.org/ploscompbiol/feed/atom", "CC BY"),
    ("eLife", "https://elifesciences.org/rss/recent.xml", "CC BY"),
    ("Rust Blog", "https://blog.rust-lang.org/feed.xml", "MIT/Apache-2.0"),
    ("Stack Overflow rust", "https://stackoverflow.com/feeds/tag?tagnames=rust&sort=newest", "CC BY-SA"),
    ("Stack Overflow python", "https://stackoverflow.com/feeds/tag?tagnames=python&sort=newest", "CC BY-SA"),
    ("Stack Overflow machine-learning", "https://stackoverflow.com/feeds/tag?tagnames=machine-learning&sort=newest", "CC BY-SA"),
]
EXTRA_SOURCES = [  # JSON APIs, licence-clean equivalents of what the
    # big AI diets use: Wikipedia (CC BY-SA) and CC-BY AI papers via
    # OpenAlex (CC0 metadata). arXiv itself is excluded: its export API
    # is robots-disallowed for us and per-paper licences vary; the
    # OpenAlex primary_location.license:cc-by filter is the clean cut.
    # Wikipedia's own /w/api.php + REST featured feed are also
    # robots-disallowed; api.wikimedia.org featured feed is allowed.
    ("Wikipedia featured", "CC BY-SA"),
    ("OpenAlex AI papers (CC-BY)", "CC BY"),
    ("Europe PMC AI papers (CC-BY)", "CC BY"),
]
CODE_TEXTS = [  # Americo's own repos: code + docs, his licence, his call
    ("Aegis README (code/docs)", "https://raw.githubusercontent.com/SimoesCTT/aegis-ai-blocker/main/README.md"),
    ("Phase Forge README (code/docs)", "https://raw.githubusercontent.com/SimoesCTT/phase-forge/main/README.md"),
    ("UniC README (code/docs)", "https://raw.githubusercontent.com/SimoesCTT/UniC/main/README.md"),
]
# The two Render instances run identical code; shard their starting
# points by hostname so they read different books first instead of
# duplicating each other step for step.
INSTANCE_SHIFT = int(hashlib.sha256(
    os.environ.get("RENDER_EXTERNAL_HOSTNAME", "local").encode()).hexdigest()[:4], 16)
REPO = "SimoesCTT/phase-forge"
import os as _os
STATE_PATH = _os.environ.get("PF_STATE_PATH") or (
    "render/state2.json" if "v4h3" in _os.environ.get("RENDER_EXTERNAL_HOSTNAME","")
    else "render/state.json")  # separate state per Render account

def codebook_phase(sym, osc):
    h = ((sym * 0x9E3779B1) ^ (osc * 0x85EBCA6B) ^ 0x27D4EB2F) & 0xFFFFFFFF
    h ^= h >> 15; h = (h * 0x2C1B3C6D) & 0xFFFFFFFF
    h ^= h >> 12; h = (h * 0x297A2D39) & 0xFFFFFFFF
    h ^= h >> 15
    return h / 4294967296.0 * math.tau

CODE_R = [[math.cos(codebook_phase(s, i)) for i in range(N)] for s in range(NSYM)]
CODE_I = [[math.sin(codebook_phase(s, i)) for i in range(N)] for s in range(NSYM)]
_lo, _hi = math.log(0.02), math.log(1.2)
THETA = [math.exp(_lo + i / (N - 1) * (_hi - _lo)) for i in range(N)]
COS_T = [math.cos(t) for t in THETA]; SIN_T = [math.sin(t) for t in THETA]
DECAY = [min(0.995, max(0.5, 1.0 - DECAY_SCALE * t)) for t in THETA]
GC, GS = 0.73736887808, 0.67549029426  # golden angle
DIM = 2 * N + 2 * N + N + 3000  # z+qpair+qborn (=640) + QTRI/QQUAD/QQUINT 3*4*250 = 3640
def _hash_uniform(seed, a, b):
    h = (seed ^ ((a * 0x9E3779B1) & 0xFFFFFFFF) ^ ((b * 0x85EBCA6B) & 0xFFFFFFFF)) & 0xFFFFFFFF
    h ^= h >> 15; h = (h * 0x2C1B3C6D) & 0xFFFFFFFF
    h ^= h >> 12; h = (h * 0x297A2D39) & 0xFFFFFFFF
    h ^= h >> 15
    return h / 4294967296.0
def _tuple_index(t, k, ord_, n):
    seed = (0x51AB3 + ord_ * 0x1000193) & 0xFFFFFFFF
    idx = int(_hash_uniform(seed, t, k) * n) % n
    for kk in range(k):
        if idx == int(_hash_uniform(seed, t, kk) * n) % n:
            idx = (idx + 1 + k) % n
    return idx
TUPLES = [[tuple(_tuple_index(t, k, ord_, N) for k in range(ord_)) for t in range(250)] for ord_ in (3, 4, 5)]

def sym_id(c):
    i = ALPHABET.find(c.lower())
    return i if i >= 0 else 0

class Brain:
    """128 phasors; context as phase/amplitude; readout learns online.
    Parallel brains differ by frequency shift + codebook phase offset,
    so each hears the same symbols in a different phase key."""
    def __init__(self, seed=0):
        self.seed=seed
        shift=seed*0.37
        self.cos_t=[math.cos(t+shift*0.01) for t in THETA]
        self.sin_t=[math.sin(t+shift*0.01) for t in THETA]
        self.code_r=[[math.cos(codebook_phase(s,i)+shift) for i in range(N)] for s in range(NSYM)] if seed else CODE_R
        self.code_i=[[math.sin(codebook_phase(s,i)+shift) for i in range(N)] for s in range(NSYM)] if seed else CODE_I
        self.zr = [0.0] * N; self.zi = [0.0] * N
        self.W = [[0.0] * DIM for _ in range(NSYM)]  # readout
        self.steps = 0; self.correct = 0; self.book = ""; self.offset = 0
        self.source = ""  # current diet label: book / feed / code
        self.lock = threading.Lock(); self.last_commit = 0; self.commits = 0
    def features(self):
        # z, then AERA Quantum qpair (tensor-product pair terms for
        # paired oscillators i, i+N/2: z_i*z_j and z_i*conj(z_j),
        # phase sum/difference) and qborn (Born probabilities |z|^2).
        # Same order as the Rust symbol bridge. Classical simulation
        # of Americo's CTT Quantum Engine primitives; no quantum claim.
        zr, zi, half = self.zr, self.zi, N // 2
        f = zr + zi
        f += [zr[i]*zr[i+half] - zi[i]*zi[i+half] for i in range(half)]
        f += [zr[i]*zi[i+half] + zi[i]*zr[i+half] for i in range(half)]
        f += [zr[i]*zr[i+half] + zi[i]*zi[i+half] for i in range(half)]
        f += [zi[i]*zr[i+half] - zr[i]*zi[i+half] for i in range(half)]
        f += [zr[i]*zr[i] + zi[i]*zi[i] for i in range(N)]
        # QTRI+QQUAD+QQUINT sampled raw tuples (same maths/order as Rust)
        for ord_, tuples in zip((3, 4, 5), TUPLES):
            pr, pi, cr, ci = [], [], [], []
            for idx in tuples:
                ar, ai, br, bi = 1.0, 0.0, 1.0, 0.0
                for k, i in enumerate(idx):
                    ar, ai = ar*zr[i]-ai*zi[i], ar*zi[i]+ai*zr[i]
                    z2 = -zi[i] if k == ord_ - 1 else zi[i]
                    br, bi = br*zr[i]-bi*z2, br*z2+bi*zr[i]
                sc = {3:0.25,4:0.125,5:0.0625}[ord_]
                pr.append(ar*sc); pi.append(ai*sc); cr.append(br*sc); ci.append(bi*sc)
            f += pr + pi + cr + ci
        return f
    def step(self, sym):
        pr, pi = self.zr[:], self.zi[:]
        for i in range(N):
            prev = i - 1 if i else N - 1
            rr = DECAY[i] * (self.cos_t[i] * pr[i] - self.sin_t[i] * pi[i])
            ri = DECAY[i] * (self.sin_t[i] * pr[i] + self.cos_t[i] * pi[i])
            cr = COUPLING * (GC * pr[prev] - GS * pi[prev])
            ci = COUPLING * (GS * pr[prev] + GC * pi[prev])
            zr = rr + cr + ALPHA * self.code_r[sym][i]
            zi = ri + ci + ALPHA * self.code_i[sym][i]
            m = math.hypot(zr, zi)
            if m > 3.0: zr, zi = zr * 3.0 / m, zi * 3.0 / m
            self.zr[i], self.zi[i] = zr, zi
    def scores(self):
        f = self.features()
        return [sum(map(mul, row, f)) for row in self.W]
    def learn_char(self, sym, nxt):
        """Step the current symbol in, predict the next, NLMS update.
        Alignment fixed 2026-12-29: this used to score/update BEFORE
        stepping `sym`, so it learned to predict `nxt` without seeing
        the current character, while /generate steps first — measured
        on held-out books: 22.6% top-1 scored pre-step vs 13.5% as
        served. Training and generation now use the same alignment;
        existing weights adapt online. Same maths, list-comprehension
        inner loops: on Render's 0.1 CPU the readout update is the
        whole budget, so it must be fast."""
        self.step(sym)
        f = self.features()
        sc = [sum(map(mul, row, f)) for row in self.W]
        pred = max(range(NSYM), key=lambda s: sc[s])
        if pred == nxt: self.correct += 1
        norm = sum(map(mul, f, f)) + 1.0
        for s, row in enumerate(self.W):
            err = (1.0 if s == nxt else 0.0) - sc[s]
            if abs(err) > 1e-9:
                g = LR * err / norm
                self.W[s] = [w + g * x for w, x in zip(row, f)]
        self.steps += 1
        return pred
    def state(self):
        return {"steps": self.steps, "correct": self.correct,
                "accuracy": round(self.correct / self.steps, 4) if self.steps else 0,
                "book": self.book, "source": self.source, "offset": self.offset, "commits": self.commits, "seed": self.seed,
                "updated_unix": int(time.time()),
                "weights_sha256": hashlib.sha256(
                    json.dumps([[round(x, 5) for x in r] for r in self.W]).encode()
                ).hexdigest()[:16],
                "W": [[round(x, 4) for x in r] for r in self.W],
                "quantum": "qpair+qborn+qtri+qquad+qquint", "dim": DIM,
                "note": "Phase Forge Render learner: 128 phasors, AERA Quantum "
                        "qpair+qborn+qtri+qquad+qquint features, NLMS readout, public-domain "
                        "literature. GitHub is its memory."}
    def load(self, st):
        if st.get("W") and len(st["W"]) == NSYM:
            # Migrate old readout widths (pre-quantum 2N) by zero-padding:
            # prior learning preserved, new quantum features start at 0.
            self.W = [[float(x) for x in (list(r) + [0.0] * DIM)[:DIM]] for r in st["W"]]
            self.steps = int(st.get("steps", 0)); self.correct = int(st.get("correct", 0))
            self.offset = int(st.get("offset", 0)); self.commits = int(st.get("commits", 0))

BRAINS=[Brain(seed=k) for k in range(K)]
BRAIN=BRAINS[0]  # back-compat: old state loads into brain 0
def ensemble_scores():
    tot=[0.0]*NSYM
    for b in BRAINS:
        for i,v in enumerate(b.scores()): tot[i]+=v/len(BRAINS)
    return tot
def total_steps(): return sum(b.steps for b in BRAINS)

# Continuous-feed bookkeeping. Seen item hashes persist in the GitHub
# state commit (capped), so a wake does not relearn yesterday's items.
FEED = {"seen": set(), "items_learned": 0, "chars_learned": 0,
        "last_poll_unix": 0, "polls": 0, "errors": {}, "active": 0, "lock": threading.Lock()}
def feed_summary():
    with FEED["lock"]:
        return {"feeds": [f[0] for f in FEEDS] + [e[0] for e in EXTRA_SOURCES], "items_learned": FEED["items_learned"],
                "chars_learned": FEED["chars_learned"], "polls": FEED["polls"],
                "last_poll_unix": FEED["last_poll_unix"], "errors": dict(FEED["errors"])}

# Distillation teacher bookkeeping. Offsets/items persist in the GitHub
# state commit; hostname sharding starts the two Renders at different
# rows so they do not learn identical dialogue in lockstep.
TEACHER = {"dolly_offset": INSTANCE_SHIFT % 15011,
           "oasst_offset": INSTANCE_SHIFT % 84437,
           "items_learned": 0, "chars_learned": 0, "cycles": 0,
           "live_calls": 0, "live_items": 0, "last_unix": 0,
           "errors": {}, "lock": threading.Lock()}
def teacher_summary():
    with TEACHER["lock"]:
        return {"sources": ["Dolly-15k dialogue (CC BY-SA-3.0, Hugging Face)",
                            "OpenAssistant oasst1 dialogue (Apache-2.0, Hugging Face)",
                            "OpenRouter :free live teacher (only if OPENROUTER_API_KEY set)"],
                "items_learned": TEACHER["items_learned"],
                "chars_learned": TEACHER["chars_learned"],
                "cycles": TEACHER["cycles"], "live_calls": TEACHER["live_calls"],
                "live_items": TEACHER["live_items"],
                "live_configured": bool(os.environ.get("OPENROUTER_API_KEY")),
                "dolly_offset": TEACHER["dolly_offset"],
                "oasst_offset": TEACHER["oasst_offset"],
                "last_unix": TEACHER["last_unix"], "errors": dict(TEACHER["errors"])}

def gh(method, path, payload=None):
    tok = os.environ.get("GITHUB_TOKEN", "")
    if not tok: return None
    req = urllib.request.Request(
        f"https://api.github.com{path}", method=method,
        data=json.dumps(payload).encode() if payload else None,
        headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json",
                 "User-Agent": "phase-forge-render"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read() or b"{}")
    except Exception as e:
        print("github", method, path, "failed:", e, flush=True); return None

def load_state_from_github():
    # Public raw read needs no token.
    try:
        url = f"https://raw.githubusercontent.com/{REPO}/main/{STATE_PATH}"
        with urllib.request.urlopen(url, timeout=30) as r:
            st=json.loads(r.read())
            if st.get("brains"):
                for b,bs in zip(BRAINS,st["brains"]): b.load(bs)
            else: BRAIN.load(st)
            BOOKS_READ.update(int(x) for x in st.get("books_read", []))
            with FEED["lock"]:
                FEED["seen"] = set(st.get("feed_seen", [])[-4000:])
                FEED["items_learned"] = int(st.get("feed_items_learned", 0))
            t = st.get("teacher") or {}
            with TEACHER["lock"]:
                # Keep this instance's shard if no saved offset yet.
                if t.get("dolly_offset") is not None:
                    TEACHER["dolly_offset"] = int(t["dolly_offset"]) % 15011
                if t.get("oasst_offset") is not None:
                    TEACHER["oasst_offset"] = int(t["oasst_offset"]) % 84437
                TEACHER["items_learned"] = int(t.get("items_learned", 0))
                TEACHER["chars_learned"] = int(t.get("chars_learned", 0))
        print(f"resumed from GitHub state: steps={total_steps()}", flush=True)
    except Exception as e:
        print("no prior GitHub state (fresh brain):", e, flush=True)

def commit_state():
    if not os.environ.get("GITHUB_TOKEN"):
        print("GITHUB_TOKEN unset: state kept in memory only this wake", flush=True)
        return False
    cur = gh("GET", f"/repos/{REPO}/contents/{STATE_PATH}")
    with FEED["lock"]:
        seen = sorted(FEED["seen"])[-4000:]; items = FEED["items_learned"]
    with TEACHER["lock"]:
        teacher = {k: TEACHER[k] for k in
                   ("dolly_offset", "oasst_offset", "items_learned", "chars_learned")}
    st={"reservoirs":len(BRAINS),"steps":total_steps(),"books_read":sorted(BOOKS_READ),
        "brains":[b.state() for b in BRAINS],
        "feed_seen":seen,"feed_items_learned":items,"teacher":teacher}
    payload = {"message": "render: phase AI learned, state committed [skip ci]",
               "content": base64.b64encode(json.dumps(st).encode()).decode(),
               "branch": "main"}
    if cur and cur.get("sha"): payload["sha"] = cur["sha"]
    ok = gh("PUT", f"/repos/{REPO}/contents/{STATE_PATH}", payload)
    if ok:
        BRAIN.commits += 1; BRAIN.last_commit = time.time()
        print(f"state committed to GitHub (steps={st['steps']})", flush=True)
    return bool(ok)

_ROBOTS = {}
def robots_allow(url):
    """Respect robots.txt (cached per host). If robots cannot be read,
    allow: feeds/books here are published for syndication/reading, and
    a missing robots file is not a prohibition. Explicit Disallow wins."""
    host = _urlparse(url).netloc
    if host not in _ROBOTS:
        rp = RobotFileParser()
        try:
            req = urllib.request.Request(f"https://{host}/robots.txt", headers={
                "User-Agent": "phase-forge-render (licence-clean learner)"})
            with urllib.request.urlopen(req, timeout=20) as r:
                rp.parse(r.read().decode("utf-8", "ignore").splitlines())
        except Exception:
            rp = None  # unreadable robots is not a prohibition
        _ROBOTS[host] = rp
    rp = _ROBOTS[host]
    return True if rp is None else rp.can_fetch("phase-forge-render", url)

def fetch_text(url, timeout=60):
    if not robots_allow(url):
        raise PermissionError(f"robots.txt disallows {url}")
    req = urllib.request.Request(url, headers={
        "User-Agent": "phase-forge-render (licence-clean learner; +https://simoesctt.github.io/phase-forge/)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "ignore")

def fetch_book(gid):
    text = None; last = None
    for url in (f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt",
                f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
                f"https://www.gutenberg.org/files/{gid}/{gid}-8.txt"):
        try: text = fetch_text(url); break
        except Exception as e: last = e
    if text is None: raise last
    # Strip the Gutenberg header/footer: licence boilerplate is not diet.
    m = re.search(r"\*\*\* START OF.*?\*\*\*", text, re.S)
    if m: text = text[m.end():]
    m = re.search(r"\*\*\* END OF", text)
    if m: text = text[:m.start()]
    return text

def learn_text(brain, text, label, chunk=250, pause=0.02, priority=False):
    """Learn a bounded text in small chunks, yielding the CPU between
    chunks so HTTP and the book threads are not starved on 0.1 CPU."""
    ids = [sym_id(c) for c in text]
    brain.source = label
    if priority:
        with FEED["lock"]: FEED["active"] += 1
    try:
        return _learn_ids(brain, ids, chunk, pause)
    finally:
        if priority:
            with FEED["lock"]: FEED["active"] -= 1

def _learn_ids(brain, ids, chunk, pause):
    for pos in range(0, max(0, len(ids) - 1), chunk):
        seg = ids[pos:pos + chunk + 1]
        with brain.lock:
            for k in range(len(seg) - 1):
                brain.learn_char(seg[k], seg[k + 1])
        if pause: time.sleep(pause)
    return max(0, len(ids) - 1)

_TAG = re.compile(r"<[^>]+>")
def clean_html(s):
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub(" ", s or ""))).strip()

def parse_feed(xml_text):
    """RSS 2.0 + Atom, stdlib only. Returns [(guid, title, summary)]."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        # Some publishers emit bare & / control chars (NASA Science did):
        # sanitize and retry once rather than dropping the feed.
        fixed = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", xml_text)
        fixed = re.sub(r'"(?=[a-zA-Z_][\w.:-]*=)', '" ', fixed)  # glued attrs
        fixed = re.sub(r"&(?!(#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);)", "&amp;", fixed)
        # HTML entities (&nbsp; etc.) are undefined in XML: expand them.
        fixed = re.sub(r"&([a-zA-Z]+);",
                       lambda mm: mm.group(0) if mm.group(1) in
                       ("amp", "lt", "gt", "quot", "apos")
                       else html.unescape(mm.group(0)), fixed)
        root = ET.fromstring(fixed)
    items = []
    for el in root.iter():
        if el.tag.rsplit("}", 1)[-1] not in ("item", "entry"):
            continue
        fields = {}
        for child in el:
            name = child.tag.rsplit("}", 1)[-1]
            if name == "link" and not (child.text or "").strip():
                fields[name] = child.get("href", "")
            elif name in ("title", "description", "summary", "guid", "id", "link"):
                fields.setdefault(name, "".join(child.itertext()).strip())
        title = clean_html(fields.get("title", ""))
        summary = clean_html(fields.get("description") or fields.get("summary", ""))
        guid = fields.get("guid") or fields.get("id") or fields.get("link") or title
        if title or summary:
            items.append((guid, title, summary))
    return items

def extra_items():
    """Wikipedia featured + OpenAlex CC-BY AI papers. [(source,guid,title,text)]"""
    import datetime
    out = []
    d = datetime.datetime.now(datetime.timezone.utc).date() - datetime.timedelta(days=1)
    try:
        j = json.loads(fetch_text(
            f"https://api.wikimedia.org/feed/v1/wikipedia/en/featured/{d:%Y/%m/%d}", timeout=45))
        tfa = j.get("tfa") or {}
        if tfa.get("extract"):
            out.append(("Wikipedia featured", f"tfa-{d}-{tfa.get('title')}",
                        tfa.get("title", ""), tfa["extract"]))
        for a in ((j.get("mostread") or {}).get("articles") or [])[:5]:
            if a.get("extract"):
                out.append(("Wikipedia featured", f"mr-{d}-{a.get('title')}",
                            a.get("title", ""), a["extract"]))
        for o in (j.get("onthisday") or [])[:5]:
            if o.get("text"):
                out.append(("Wikipedia featured", f"otd-{d}-{o['text'][:60]}",
                            "On this day", o["text"]))
    except Exception as e:
        print(f"[feed] Wikipedia featured failed: {e}", flush=True)
        with FEED["lock"]: FEED["errors"]["Wikipedia featured"] = str(e)[:120]
    try:
        url = ("https://api.openalex.org/works?filter=primary_location.license:cc-by,"
               "concepts.id:C154945302&sort=publication_date:desc&per-page=10"
               "&select=id,title,abstract_inverted_index,publication_date"
               "&mailto=amexsimoes@gmail.com")
        j = json.loads(fetch_text(url, timeout=45))
        for w in j.get("results", []):
            inv = w.get("abstract_inverted_index") or {}
            words = sorted(((pos, word) for word, poss in inv.items() for pos in poss))
            abstract = " ".join(word for _, word in words)
            if w.get("title"):
                out.append(("OpenAlex AI papers (CC-BY)", w.get("id", w["title"]),
                            w["title"], abstract))
    except Exception as e:
        print(f"[feed] OpenAlex failed: {e}", flush=True)
        with FEED["lock"]: FEED["errors"]["OpenAlex AI papers (CC-BY)"] = str(e)[:120]
    try:
        from urllib.parse import quote as _q
        q = _q('("machine learning" OR "artificial intelligence") '
               'AND OPEN_ACCESS:Y AND LICENSE:"cc by"')
        url = (f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}"
               "&format=json&pageSize=10&sort_date:y&resultType=core")
        j = json.loads(fetch_text(url, timeout=45))
        for r in (j.get("resultList") or {}).get("result", []):
            if r.get("license") == "cc by" and r.get("title"):
                out.append(("Europe PMC AI papers (CC-BY)",
                            r.get("id") or r["title"], r["title"],
                            clean_html(r.get("abstractText") or "")))
    except Exception as e:
        print(f"[feed] Europe PMC failed: {e}", flush=True)
        with FEED["lock"]: FEED["errors"]["Europe PMC AI papers (CC-BY)"] = str(e)[:120]
    return out

def feed_learner():
    """Poll licence-clean feeds; learn only new items, round-robin
    across brains, capped per poll so a backlog cannot monopolise
    the free CPU. Poll interval default 30 min: polite, continuous."""
    poll = int(os.environ.get("FEED_POLL_SEC", "1800"))
    max_items = int(os.environ.get("FEED_MAX_ITEMS", "5"))
    char_budget = int(os.environ.get("FEED_CHAR_BUDGET", "6000"))
    time.sleep(20)  # let books/state load first
    turn = INSTANCE_SHIFT
    while True:
        budget = char_budget
        for name, url, licence in FEEDS:
            try:
                items = parse_feed(fetch_text(url, timeout=45))[:max_items]
            except Exception as e:
                with FEED["lock"]: FEED["errors"][name] = str(e)[:120]
                print(f"[feed] {name} failed: {e}", flush=True); continue
            with FEED["lock"]: FEED["errors"].pop(name, None)
            for guid, title, summary in items:
                if budget <= 0: break  # unseen items wait for next poll
                h = hashlib.sha256(f"{name}|{guid}".encode()).hexdigest()[:16]
                with FEED["lock"]:
                    if h in FEED["seen"]: continue
                    FEED["seen"].add(h)
                text = f"\n{name}: {title}. {summary}\n"[:1500]
                budget -= len(text)
                brain = BRAINS[turn % len(BRAINS)]; turn += 1
                n = learn_text(brain, text, f"feed:{name}", priority=True)
                with FEED["lock"]:
                    FEED["items_learned"] += 1; FEED["chars_learned"] += n
                print(f"[feed] {name} -> brain{brain.seed} '{title[:60]}' "
                      f"items={FEED['items_learned']} total={total_steps()}", flush=True)
            time.sleep(2)  # polite spacing between publishers
        for name, guid, title, summary in extra_items():
            if budget <= 0: break
            h = hashlib.sha256(f"{name}|{guid}".encode()).hexdigest()[:16]
            with FEED["lock"]:
                if h in FEED["seen"]: continue
                FEED["seen"].add(h)
            text = f"\n{name}: {title}. {summary}\n"[:1500]
            budget -= len(text)
            brain = BRAINS[turn % len(BRAINS)]; turn += 1
            n = learn_text(brain, text, f"feed:{name}", priority=True)
            with FEED["lock"]:
                FEED["items_learned"] += 1; FEED["chars_learned"] += n
            print(f"[feed] {name} -> brain{brain.seed} '{title[:60]}' "
                  f"items={FEED['items_learned']} total={total_steps()}", flush=True)
        # Code diet: own-repo docs, refreshed each poll cycle, small.
        for label, url in CODE_TEXTS:
            try: text = fetch_text(url, timeout=45)
            except Exception as e:
                print(f"[code] {label} failed: {e}", flush=True); continue
            h = hashlib.sha256(text.encode()).hexdigest()[:16]
            with FEED["lock"]:
                if h in FEED["seen"]: continue
                FEED["seen"].add(h)
            brain = BRAINS[turn % len(BRAINS)]; turn += 1
            learn_text(brain, text[:20000], f"code:{label}", priority=True)
            print(f"[code] {label} -> brain{brain.seed} total={total_steps()}", flush=True)
        with FEED["lock"]:
            FEED["polls"] += 1; FEED["last_poll_unix"] = int(time.time())
            if len(FEED["seen"]) > 8000:  # bound memory
                FEED["seen"] = set(sorted(FEED["seen"])[-4000:])
        time.sleep(poll)

def hf_rows(dataset, offset, length):
    """Hugging Face datasets-server rows API: free, no key, no payment.
    Only licence-clean dialogue corpora are ever requested here."""
    from urllib.parse import quote as _q
    url = (f"https://datasets-server.huggingface.co/rows?dataset={_q(dataset, safe='')}"
           f"&config=default&split=train&offset={offset}&length={length}")
    j = json.loads(fetch_text(url, timeout=45))
    return [r["row"] for r in j.get("rows", [])], int(j.get("num_rows_total") or 0)

TEACHER_TOPICS = [
    "greeting a friend and asking how their day is going",
    "explaining how rain forms, simply",
    "helping someone fix a bicycle tyre",
    "asking for directions in a new city",
    "explaining what a computer program is",
    "talking about cooking rice well",
    "helping a student understand fractions",
    "discussing the weather in Singapore",
    "explaining why the moon changes shape",
    "helping someone write a polite email",
    "talking about football and cricket",
    "explaining how to plant tomatoes",
    "helping someone learn to code in Rust",
    "discussing a good book and why it matters",
    "explaining electricity to a child",
    "planning a trip to the beach",
    "helping someone fix a leaking tap",
    "talking about music and learning an instrument",
    "explaining what gravity does",
    "helping someone save money each week",
    "discussing history: how ships crossed oceans",
    "explaining how vaccines train the body",
    "helping someone choose a phone",
    "talking about the stars and planets",
]

def openrouter_teacher():
    """Optional live teacher. FREE ONLY, enforced here: the model id
    must be openrouter/free or end in :free, anything else is refused
    before any request, so this can never bill. No key -> no calls.
    Returns dialogue text or None; 402/429/errors just back off."""
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        return None
    model = os.environ.get("TEACHER_MODEL", "openrouter/free")
    if model != "openrouter/free" and not model.endswith(":free"):
        with TEACHER["lock"]:
            TEACHER["errors"]["openrouter"] = f"refused non-free model {model}"
        print(f"[teacher] refused non-free model {model}", flush=True)
        return None
    topic = TEACHER_TOPICS[(int(time.time()) // 3600 + INSTANCE_SHIFT)
                          % len(TEACHER_TOPICS)]
    payload = {"model": model, "max_tokens": 400, "temperature": 0.8,
               "messages": [
                   {"role": "system", "content":
                    "Write a short, natural teaching dialogue. Plain English, "
                    "short sentences. Format exactly as alternating lines "
                    "starting 'user:' and 'assistant:'. No preamble."},
                   {"role": "user", "content":
                    f"A dialogue about {topic}. Six to ten exchanges."}]}
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions", method="POST",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}",
                 "Content-Type": "application/json",
                 "User-Agent": "phase-forge-render (free teacher)"})
    with TEACHER["lock"]:
        TEACHER["live_calls"] += 1
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            j = json.loads(r.read())
        text = j["choices"][0]["message"]["content"].strip()
        with TEACHER["lock"]:
            TEACHER["errors"].pop("openrouter", None)
        return text[:3000] if text else None
    except Exception as e:  # 402 no credits / 429 free cap: stop, never pay
        with TEACHER["lock"]:
            TEACHER["errors"]["openrouter"] = str(e)[:120]
        print(f"[teacher] openrouter free call failed, backing off: {e}", flush=True)
        return None

def teacher_learner():
    """Distillation diet, all day while awake: every cycle pull a small
    batch of licence-clean dialogue (Dolly + OpenAssistant) from the
    Hugging Face datasets-server, format as user:/assistant: turns,
    learn round-robin across brains with feed priority. Hourly, if a
    free OpenRouter key is configured, one live-teacher dialogue joins
    (2 instances x 24 = 48/day, under the 50/day :free cap)."""
    every = int(os.environ.get("TEACHER_EVERY_SEC", "600"))
    rows = int(os.environ.get("TEACHER_ROWS", "6"))
    budget_max = int(os.environ.get("TEACHER_CHAR_BUDGET", "4500"))
    time.sleep(45)  # let state/books/feeds settle first
    turn = INSTANCE_SHIFT
    last_live = 0.0
    while True:
        budget = budget_max
        texts = []  # (label, text)
        # Dolly-15k: human instruction/response, CC BY-SA-3.0.
        try:
            with TEACHER["lock"]:
                off = TEACHER["dolly_offset"]
            batch, total = hf_rows("databricks/databricks-dolly-15k", off, rows)
            with TEACHER["lock"]:
                TEACHER["dolly_offset"] = (off + max(1, len(batch))) % (total or 15011)
                TEACHER["errors"].pop("dolly", None)
            for r in batch:
                q, a = (r.get("instruction") or "").strip(), (r.get("response") or "").strip()
                if q and a:
                    texts.append(("teacher:dolly",
                                  f"\nuser: {q}\nassistant: {a}\n"[:1100]))
        except Exception as e:
            with TEACHER["lock"]:
                TEACHER["errors"]["dolly"] = str(e)[:120]
            print(f"[teacher] dolly failed: {e}", flush=True)
        # OpenAssistant oasst1: human dialogue, Apache-2.0. English,
        # not deleted, not synthetic; role becomes the turn label.
        try:
            with TEACHER["lock"]:
                off = TEACHER["oasst_offset"]
            # English rows cluster by conversation tree, so scan a
            # wider window and keep the first `rows` English turns.
            batch, total = hf_rows("OpenAssistant/oasst1", off, rows * 8)
            with TEACHER["lock"]:
                TEACHER["oasst_offset"] = (off + max(1, len(batch))) % (total or 84437)
                TEACHER["errors"].pop("oasst", None)
            kept = 0
            for r in batch:
                if kept >= rows:
                    break
                if (r.get("lang") != "en" or r.get("deleted")
                        or r.get("synthetic") or r.get("review_result") is False):
                    continue
                body = (r.get("text") or "").strip()
                if not body:
                    continue
                who = "user" if r.get("role") == "prompter" else "assistant"
                texts.append(("teacher:oasst", f"\n{who}: {body}\n"[:1100]))
                kept += 1
        except Exception as e:
            with TEACHER["lock"]:
                TEACHER["errors"]["oasst"] = str(e)[:120]
            print(f"[teacher] oasst failed: {e}", flush=True)
        # Live free-model teacher, at most hourly per instance.
        if time.time() - last_live >= 3600:
            last_live = time.time()
            live = openrouter_teacher()
            if live:
                texts.insert(0, ("teacher:openrouter-free", "\n" + live + "\n"))
                with TEACHER["lock"]:
                    TEACHER["live_items"] += 1
        for label, text in texts:
            if budget <= 0:
                break
            budget -= len(text)
            brain = BRAINS[turn % len(BRAINS)]; turn += 1
            n = learn_text(brain, text, label, priority=True)
            with TEACHER["lock"]:
                TEACHER["items_learned"] += 1; TEACHER["chars_learned"] += n
            print(f"[teacher] {label} -> brain{brain.seed} "
                  f"items={TEACHER['items_learned']} total={total_steps()}", flush=True)
        with TEACHER["lock"]:
            TEACHER["cycles"] += 1; TEACHER["last_unix"] = int(time.time())
        time.sleep(every)

def learner_one(brain, start_book):
    # No-repeat shard: 2 Render services x len(BRAINS) brains partition
    # the 600-book catalogue; a brain repeats only after its shard is
    # exhausted. BOOKS_READ persists via the GitHub state commit.
    chunk = min(250, int(os.environ.get("LEARN_CHUNK", "250")))
    slot = 1 if "v4h3" in os.environ.get("RENDER_EXTERNAL_HOSTNAME", "") else 0
    shards = 2 * len(BRAINS); shard = slot * len(BRAINS) + start_book
    per = (len(BOOKS) + shards - 1) // shards
    start, end = shard * per, min(len(BOOKS), (shard + 1) * per)
    cursor = start + (brain.steps // 400000) % max(1, end - start)
    while True:
        idx = None
        for k in range(end - start):
            cand = start + (cursor - start + k) % (end - start)
            if BOOKS[cand][0] not in BOOKS_READ: idx = cand; break
        if idx is None:
            for j in range(start, end): BOOKS_READ.discard(BOOKS[j][0])
            idx = start
        cursor = idx + 1 if idx + 1 < end else start
        gid, title = BOOKS[idx]; BOOKS_READ.add(gid)
        try: text = fetch_book(gid)
        except Exception as e:
            print("fetch failed", title, e, flush=True); time.sleep(10); continue
        brain.book = title; brain.source = f"book:{title}"
        ids = [sym_id(c) for c in text]
        pos = 0
        while pos + chunk < len(ids):
            with brain.lock:
                for k in range(pos, pos + chunk):
                    brain.learn_char(ids[k], ids[k + 1])
                brain.offset = pos + chunk
            print(f"[brain{brain.seed}] {title} @{pos} steps={brain.steps} total={total_steps()} acc={brain.correct/max(1,brain.steps):.4f}", flush=True)
            pos += chunk; time.sleep(0.2)
            while FEED["active"]: time.sleep(0.5)  # fresh feed first
        brain.offset = 0

def committer():
    commit_every = int(os.environ.get("COMMIT_EVERY_SEC", "900"))
    # A state commit pushes to main, which redeploys both Render
    # services. Committing 30s after wake therefore looped restarts
    # and feed items never finished. First commit waits a full cycle.
    BRAIN.last_commit = time.time()
    while True:
        if time.time() - BRAIN.last_commit >= commit_every: commit_state()
        time.sleep(60)

PEERS = ["https://phase-forge.onrender.com/health",
         "https://phase-forge-v4h3.onrender.com/health"]

def peer_pinger():
    # Both Render learners ping each other every 10 minutes so neither
    # sleeps (free tier sleeps after ~15 idle minutes). The GitHub
    # keepalive workflow wakes Render 1; Render 1 then wakes Render 2.
    while True:
        for url in PEERS:
            try:
                with urllib.request.urlopen(url, timeout=120) as r: r.read()
            except Exception as e:
                print(f"[peer] ping {url} failed: {e}", flush=True)
        time.sleep(600)

def learner():
    load_state_from_github()
    for k,b in enumerate(BRAINS):
        threading.Thread(target=learner_one,args=(b,k),daemon=True).start()
    threading.Thread(target=peer_pinger, daemon=True).start()
    threading.Thread(target=feed_learner, daemon=True).start()
    threading.Thread(target=teacher_learner, daemon=True).start()
    committer()

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        from urllib.parse import urlparse, parse_qs
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == "/health":
            fs = feed_summary(); ts = teacher_summary()
            self.send_json({"ok": True, "steps": total_steps(), "reservoirs": len(BRAINS), "quantum": "qpair+qborn+qtri+qquad+qquint", "dim": DIM, "books": [b.book for b in BRAINS], "book_count": len(BOOKS), "books_read": len(BOOKS_READ), "sources": [b.source for b in BRAINS], "feed_items_learned": fs["items_learned"], "feed_polls": fs["polls"], "feeds": fs["feeds"], "teacher_items_learned": ts["items_learned"], "teacher_chars_learned": ts["chars_learned"], "teacher_live_configured": ts["live_configured"], "teacher": ts["sources"]})
        elif u.path == "/state":
            st={"reservoirs":len(BRAINS),"steps":total_steps(),"feed":feed_summary(),"teacher":teacher_summary(),
            "book_count":len(BOOKS),"books_read":len(BOOKS_READ),"feed_licences":{**{f[0]:f[2] for f in FEEDS}, **dict(EXTRA_SOURCES)},
            "brains":[{k:v for k,v in b.state().items() if k!="W"} for b in BRAINS]}
            self.send_json(st)
        elif u.path in ("/predict", "/generate"):
            text = (q.get("text") or ["the quick brown fox"])[0][:500]
            saved=[(b.zr[:],b.zi[:]) for b in BRAINS]
            for b in BRAINS:
                for c in text: b.step(sym_id(c))
            sc = ensemble_scores()
            top = sorted(range(NSYM), key=lambda s: -sc[s])[:5]
            gen = ""
            if u.path == "/generate":
                for _ in range(160):
                    s = ensemble_scores(); nxt = max(range(NSYM), key=lambda i: s[i])
                    gen += ALPHABET[nxt]
                    for b in BRAINS: b.step(nxt)
            for b,(zr,zi) in zip(BRAINS,saved): b.zr,b.zi=zr,zi
            self.send_json({"text": text,
                            "next_top5": [{"char": ALPHABET[s], "score": round(sc[s], 4)} for s in top],
                            "generated": gen, "steps_learned": total_steps(), "reservoirs": len(BRAINS)})
        elif u.path == "/":
            body = (f"<!doctype html><title>Phase Forge — alive on Render</title>"
                    f"<h1>Phase Forge</h1><p>Phase AI learning public-domain literature "
                    f"on free CPU. GitHub is its memory.</p>"
                    f"<p>{len(BRAINS)} parallel reservoirs · steps learned: {total_steps()} · reading: {', '.join(b.book or 'waking' for b in BRAINS)} · "
                    f"<a href='/state'>state</a> · <a href='/predict?text=greetings%20my%20friend'>predict</a> · "
                    f"<a href='/generate?text=the%20quick%20brown%20fox'>generate</a> · "
                    f"<a href='https://simoesctt.github.io/phase-forge/'>webpage</a></p>").encode()
            self.send_response(200); self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)
        else:
            self.send_json({"error": "not found"}, 404)

if __name__ == "__main__":
    threading.Thread(target=learner, daemon=True).start()
    port = int(os.environ.get("PORT", "10000"))
    print(f"phase-forge-render on :{port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()

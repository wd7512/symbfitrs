//! Shapes FRONTIER rescue test (Round 3 gate context: S counts panel +
//! frontier; frontier cases are never timed for speed, only counted solved
//! or not in the quality run). Question: do the structural starts prototyped
//! in shapesprof.rs raise S on the shapes frontier cases?
//!
//! Case set: shapes ids that are in bench/panel/panel-v2.json's "frontier"
//! list (read at runtime below) AND in the gate compact workload.
//! Panel-v2 frontier contains 201 ids total; the shapes subset is 36 of the
//! 200 shapes workload cases (164 panel + 36 frontier).
//!
//! Case construction (exact gate cases, not distributional proxies):
//! bench/gate/workload.py `_cases(compact=True)` -> `_suite("synthetic_scale",
//! 25 ms, bench/configs/compact)` with cfg.seed = 42 (bench/config.py SEED;
//! the toml sets no seed), rng = np.random.default_rng(42). The synthetic
//! dataset in that toml is built first and consumes the stream, then
//! bench/suites/shapes.py `build` (n_curves=10) draws, per shape in dict
//! order and curve i=0..10: x per shapes.py:34-37 (linspace(0.01,1,128) for
//! 1-var shapes, rng.uniform(0.01,1,(128,3)) for xyz), truth =
//! centre*U[0.8,1.2], near = truth*U[0.95,1.05], far = truth*U[0.4,1.6],
//! y = model.predict(truth), ref_loss = 0.
//! Target per workload.py `_suite`: reference = 0, slack =
//! 1e-8*max(|reference|,1e-8) = 1e-16, target_loss = (0+slack)*denom with
//! denom = max(mean(y^2),1e-12) (mean_square norm), param_tol = 1e-4.
//! The truth / far-start / target constants below were generated from
//! build_compact_workload() filtered to the frontier shapes ids (36 cases)
//! and are embedded verbatim (full repr precision); the only xyz frontier
//! case (interaction/6) also embeds its exact x columns. y is regenerated
//! here through the compiled tape at truth (Problem with y=0 trick, as in
//! shapesprof.rs), so it is bit-consistent with the Rust tape; vs the numpy
//! predict path this differs by at most ulps and the truth loss is 0.
//! Expressions are the gate symbolic_form strings from the workload rows.
//! No RNG is used in this bin at run time: fully deterministic.
//!
//! Protocol per frontier case (single timed fit per arm):
//!   baseline at 25 ms (workload budget) from the far start,
//!   baseline at 500 ms (gate quality budget = 25 * deadline_mult 20,
//!   bench/gate/policy.toml) from the far start — solvability ceiling,
//!   structural start (where a lever exists) + fit at 25 ms; estimator time
//!   is measured and added to the structural wall time.
//! "Keep best": best@25 = baseline25 OR structural25 solved.
//!
//! Solved = gate quality definition (bench/gate/quality.py solved() +
//! worker.py parameter_error): status in {converged, stalled}, plain-MSE
//! loss <= target_loss, and gate relative param err
//! max_i |est_i-truth_i|/max(|truth_i|,1) <= 1e-4 (no orbit equivalence in
//! the gate for shapes: equivalent_truth is empty for these rows). An
//! orbit-aware absolute param err (copied from shapesprof.rs) is reported
//! as a diagnostic only.
//!
//! Structural levers (copied from shapesprof.rs, see there for derivation):
//!   am_carrier:    ESPRIT K=3 (am_esprit_start; freqs {d-c,d,d+c}).
//!   pseudo_voigt:  peak + variable-projection pattern search (pv_peak_start).
//!   lorentzian:    same peak+varpro idea adapted to the 2-amplitude model
//!                  (lorentz_peak_start: basis [lorentz(b,c), 1], LS amps
//!                  [a,d], pattern search on (b,c)).
//!   chirp:         phase-unwrap estimator (chirp_phase_start).
//!   hill, interaction: no lever in shapesprof.rs -> n/a (baseline only).
//!
//! 2x criterion: class = "shapes frontier cases"; metric = S rescue count
//! (structural solves beyond baseline, both @25 ms and vs the 500 ms quality
//! ceiling) and median time-to-target on newly solved. Negative is fine.
#![allow(dead_code)]

use std::collections::HashSet;
use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use symbfitrs::problem::Problem;
use symbfitrs::{compile, Data, FitOptions, Model};

// --------------------------------------------------------------------- shapes

struct ShapeDef {
    name: &'static str,
    expr: &'static str, // gate symbolic_form string (workload row)
    vars: &'static [&'static str],
}

const SHAPE_LORENTZIAN: usize = 0;
const SHAPE_PSEUDO_VOIGT: usize = 1;
const SHAPE_HILL: usize = 2;
const SHAPE_CHIRP: usize = 3;
const SHAPE_AM_CARRIER: usize = 4;
const SHAPE_INTERACTION: usize = 5;

const SHAPES: &[ShapeDef] = &[
    ShapeDef {
        name: "lorentzian",
        expr: "a/(1 + (-b + x)**2/c**2) + d",
        vars: &["x"],
    },
    ShapeDef {
        name: "pseudo_voigt",
        expr: "a*exp(-0.6931471805599453*(-b + x)**2/c**2) + d/(1 + (-b + x)**2/c**2) + e",
        vars: &["x"],
    },
    ShapeDef {
        name: "hill",
        expr: "a*x**b/(c**b + x**b) + d",
        vars: &["x"],
    },
    ShapeDef {
        name: "chirp",
        expr: "a*sin(b*x + c*x**2 + d)",
        vars: &["x"],
    },
    ShapeDef {
        name: "am_carrier",
        expr: "a*(b*cos(c*x) + 1)*sin(d*x)",
        vars: &["x"],
    },
    ShapeDef {
        name: "interaction",
        expr: "a*exp(-b*x*y) + c*sin(d*y*z)",
        vars: &["x", "y", "z"],
    },
];

// Exact x columns of shapes/interaction/6/far (the only xyz frontier case),
// from the compact workload row (rng.uniform(0.01,1,(128,3)) column split).
const INTERACTION6_X: &[&[f64]] = &[
        &[
        0.13085881013082803, 0.5081333798849066, 0.9244675026945628, 0.9476790595407263, 0.8642868541603707, 0.16360930964569897,
        0.5370934528249357, 0.3239889923781282, 0.7687471608205452, 0.8575660305477907, 0.585312828808281, 0.37881114171793173,
        0.3774259268940784, 0.4047195325229956, 0.48059808512640867, 0.49080895287966997, 0.03327632623415406, 0.285281719700653,
        0.6856465288757573, 0.5761398075718602, 0.6435002435336592, 0.4262457848075862, 0.31685982692336223, 0.0684499629716793,
        0.8622472527911269, 0.9245783841061868, 0.5179977795881056, 0.22393005927317233, 0.9429567242366103, 0.24289285842851743,
        0.5918072229376018, 0.4106863977744837, 0.14442045859839894, 0.7038424922715552, 0.3361732998799787, 0.7582468040317792,
        0.14517675747743125, 0.47781227229637274, 0.1684637672103058, 0.8538051998576636, 0.3758863789268295, 0.63046081416341,
        0.43420000060303504, 0.7275800495231476, 0.49444262465577865, 0.912376103912546, 0.9208548588844748, 0.23141412986110046,
        0.48998455155457993, 0.8792562951880597, 0.24673544858679403, 0.049167705974325765, 0.618883022100707, 0.2806556681955219,
        0.9374777688542753, 0.7880061248726727, 0.02811950489350806, 0.26948558516009136, 0.6737155819567131, 0.3828528039520891,
        0.38360160176844066, 0.884853827946528, 0.4655416036369579, 0.6590303063182938, 0.21376256555231238, 0.356050608332334,
        0.20293372531663334, 0.5427623707663705, 0.8852425142459173, 0.7984861986333576, 0.5083270946791958, 0.6570410952106032,
        0.5150462078266702, 0.8548637539264082, 0.9815293597655794, 0.8336159058891003, 0.10107594146222197, 0.6526790427298831,
        0.5548328414972002, 0.5166826799970441, 0.46779432643015695, 0.9057060977697509, 0.620991241875632, 0.2184300736759932,
        0.7152951536813115, 0.5003158550157479, 0.9331296956856334, 0.9147254416074226, 0.34826077526441684, 0.5286595749840644,
        0.4629299926694453, 0.2684231742261432, 0.1849020637424608, 0.2262317236703717, 0.3566938247190731, 0.6215756836637419,
        0.16128638735266748, 0.09789486153876283, 0.18444424411717494, 0.5395875720878806, 0.03515675806390786, 0.9194638886960897,
        0.13998254775213276, 0.9119605200294818, 0.23197812217058109, 0.9086435292185275, 0.6290786667594805, 0.7883149295995086,
        0.3730831636647588, 0.4560319587376854, 0.9878831964231566, 0.979785068890914, 0.9143289196617135, 0.7904457117599468,
        0.7342344496467365, 0.6527082685915128, 0.14084925726102399, 0.636438977992526, 0.6220733833169655, 0.2153177781986686,
        0.5869771082493748, 0.7624479019035263, 0.6571793444624888, 0.636244661309509, 0.28289117037280526, 0.3492505154336631,
        0.7540889287274337, 0.4598477940836986,
    ],
    &[
        0.3150196651301294, 0.6576677845297606, 0.17402895482489997, 0.7355645998878036, 0.07064968364861245, 0.2719253228380579,
        0.4317841374816916, 0.09460288430734158, 0.47934485801983423, 0.7930443198647533, 0.9021382050894232, 0.2039423596587909,
        0.7929942020460807, 0.34733385836932384, 0.6574782774951049, 0.5417020705165294, 0.22346767835889972, 0.023683713405893703,
        0.7548853452422274, 0.7480531690126276, 0.6939541401388007, 0.8900692613573583, 0.6811839287650436, 0.8717870566513264,
        0.8903432093070666, 0.9615465080364869, 0.46903999552591624, 0.6558417319382797, 0.23477553539176754, 0.05842247362190609,
        0.29627180420823185, 0.7168249641061275, 0.06601557002626174, 0.18323110010396368, 0.06618654275044664, 0.3968199758064176,
        0.10173384900086185, 0.8485212599767943, 0.08075689187207005, 0.5206890185374489, 0.5945386636783943, 0.4754497618899732,
        0.9750108718801339, 0.9452818618046219, 0.12962941681464332, 0.9808779672287333, 0.3765652748315747, 0.25590587354545197,
        0.964754348372098, 0.4658699244796092, 0.7581426214335548, 0.41592934019468986, 0.6541109700851124, 0.12080885094174272,
        0.5512153071934718, 0.5911373265074543, 0.7849585957731099, 0.272963774362292, 0.3012355110741676, 0.9803993130099491,
        0.4753227478679531, 0.9908937980859048, 0.3370084677574223, 0.36973086843706954, 0.6970537121446674, 0.07743739488481143,
        0.7379536166728146, 0.393185946355064, 0.6068068214669934, 0.7255472090350251, 0.1603670446647068, 0.9793003053024777,
        0.7267702348787619, 0.2099794658236081, 0.9693680613532577, 0.08527327162379643, 0.5105051098718798, 0.46663959585270376,
        0.46307119028089144, 0.6451297602690383, 0.42087103622286526, 0.4287524609213209, 0.022273175126628325, 0.1588626964747883,
        0.6311088976503568, 0.39528622576863537, 0.766793419562452, 0.8209440230194851, 0.33432987696580413, 0.27421573850394243,
        0.6692974594636681, 0.6237852202567116, 0.5331155799274994, 0.8767373068503452, 0.3538176754839272, 0.036279903331954626,
        0.6755951018063922, 0.7799630760015458, 0.9234158786157217, 0.6746983797345628, 0.4476307114056646, 0.4358027791250563,
        0.9361393914258093, 0.19191864152603932, 0.49786164151149526, 0.5496336913608799, 0.3950573827964429, 0.9856959305169609,
        0.4392643479621978, 0.03975808190902577, 0.9287343818557334, 0.7940346210099439, 0.9607655390007038, 0.33920633885239737,
        0.5656482838053144, 0.840034736332118, 0.4509665882200182, 0.24974059269287785, 0.40661143859495047, 0.10051748780001302,
        0.8899798602174134, 0.047247290426843745, 0.8279880569529059, 0.4680474902365769, 0.9238806877636655, 0.25632870460492835,
        0.41825237517292563, 0.8201927979604906,
    ],
    &[
        0.7655080100581224, 0.01613233719702885, 0.32571226257522684, 0.5159560384019134, 0.08552990461442779, 0.7119393712706296,
        0.7847626060246645, 0.4027987194839611, 0.9773764531720647, 0.7754487937409619, 0.5939733914247209, 0.8149639638716152,
        0.9831727920052136, 0.17839185794711782, 0.31965886975950825, 0.28248496801824446, 0.8051181399492628, 0.4306991701183483,
        0.41975935661844044, 0.8903490873271421, 0.10768837655050448, 0.16911285538546245, 0.9030532243426297, 0.22811948674405236,
        0.777727601087161, 0.9259342417205237, 0.11415419738072351, 0.13606840441959323, 0.09705167980723196, 0.17442872894840034,
        0.8031488212332649, 0.7112109488514534, 0.8435740500795487, 0.6831919778140499, 0.23647510032147392, 0.5494133993420719,
        0.24685971645302798, 0.7657577002154983, 0.23325266798137845, 0.8088335554961205, 0.5987855144827454, 0.2468472052302482,
        0.27939112884688355, 0.5705931170746583, 0.7557345176527035, 0.20964092607687596, 0.6229609882030753, 0.6227685766773801,
        0.27181928159697816, 0.1432085249740666, 0.8283674112767252, 0.4992309239595858, 0.8322531485029763, 0.1946219059044075,
        0.2269039434750639, 0.3736545209932394, 0.7202671502047606, 0.2787731492107052, 0.3172591274816605, 0.4654974228719617,
        0.7220114697983776, 0.4912035863834132, 0.7813016884818333, 0.5233562647803384, 0.25960231164239184, 0.22767173357038278,
        0.6975231105554163, 0.8905189883917061, 0.6613685645732155, 0.23265246736570497, 0.811287044955593, 0.1451445895720974,
        0.868668909210493, 0.9824977292732698, 0.6174766815986422, 0.2629058125410328, 0.9650828579160459, 0.7949073785733752,
        0.6330348992081782, 0.8046106505469467, 0.5630788818887221, 0.8492722227878088, 0.4814405458319576, 0.24209350745876967,
        0.5414845970487309, 0.8877022164271573, 0.29534230103350767, 0.13278617831677367, 0.7327463133585256, 0.23848667075253016,
        0.5136386747666376, 0.9989231846390405, 0.38189956867179653, 0.9581927974753675, 0.10084446430459369, 0.5012483144469901,
        0.9296209931887568, 0.8322624217471327, 0.6247086609949442, 0.29522804335456887, 0.7459129396679683, 0.27101121468572703,
        0.2386356251198339, 0.027951411773398823, 0.3552179451091605, 0.12659179115980027, 0.6821519319484255, 0.5808795981927647,
        0.40859552652652226, 0.2548549563346274, 0.05780607774635626, 0.012719654876185286, 0.6324704378871787, 0.5765980489334259,
        0.31155902288936266, 0.8376481327041024, 0.048351830787921046, 0.9310512896607701, 0.73414855738392, 0.09650771546677891,
        0.23053052373408414, 0.35980667246568065, 0.9437598626245676, 0.07003002809775755, 0.5870675776494095, 0.1225204574107795,
        0.9371838717218531, 0.1389352470113725,
    ],
];

struct CaseSpec {
    id: &'static str,
    shape: usize,
    truth: &'static [f64],
    p0: &'static [f64], // far start (workload row p0 for the /far id)
    target: f64,        // workload target_loss
}

// Frontier shapes cases in workload order (36). Generated from
// build_compact_workload() filtered to panel-v2 frontier shapes ids;
// splice-verified against the workload (see header).
const CASES: &[CaseSpec] = &[
        CaseSpec { id: "shapes/lorentzian/0/far", shape: 0, truth: &[1.9887737930842828, 0.4197186532195798, 0.06628134684564559, 0.21421549017270852], p0: &[1.296238364319176, 0.6633486911754933, 0.02779073130417997, 0.11839752706349176], target: 6.205448114197043e-17 },
    CaseSpec { id: "shapes/lorentzian/1/far", shape: 0, truth: &[2.2690321447533885, 0.4276323468121042, 0.07298230054211435, 0.18102279746221273], p0: &[2.353716049059577, 0.29886118465585104, 0.0985919774721855, 0.26052595819853225], target: 7.943195089643985e-17 },
    CaseSpec { id: "shapes/lorentzian/3/far", shape: 0, truth: &[1.726099536585682, 0.4726704069291849, 0.09008165404304781, 0.17053199821428983], p0: &[2.3322304224204906, 0.255134130300713, 0.08995558612090626, 0.17706250538461396], target: 5.984691839986191e-17 },
    CaseSpec { id: "shapes/lorentzian/4/far", shape: 0, truth: &[2.2261566077007386, 0.4565186691423132, 0.06740752916613527, 0.21584910740697338], p0: &[2.2470869369840436, 0.6113872461097597, 0.08526339366971677, 0.15526005756794675], target: 7.582804049416596e-17 },
    CaseSpec { id: "shapes/lorentzian/6/far", shape: 0, truth: &[2.144423478521621, 0.5985308798198332, 0.0891057363518783, 0.21147643474424038], p0: &[3.0051785405382305, 0.9147307350904365, 0.08685138530569252, 0.1194178303174839], target: 9.128044814127571e-17 },
    CaseSpec { id: "shapes/lorentzian/7/far", shape: 0, truth: &[2.0866982545697352, 0.548176452385813, 0.0759563546618701, 0.2198303086051706], p0: &[2.804920188733144, 0.22129665948638058, 0.10495753444706454, 0.16880556888643167], target: 7.663527173878193e-17 },
    CaseSpec { id: "shapes/lorentzian/8/far", shape: 0, truth: &[2.3677012507839845, 0.5518329735248727, 0.07171328911250525, 0.2383039326985185], p0: &[2.9270919925734304, 0.8686621182627233, 0.056986561555355884, 0.16176163920667366], target: 9.20307003219836e-17 },
    CaseSpec { id: "shapes/lorentzian/9/far", shape: 0, truth: &[1.6234053771577646, 0.4692689876955575, 0.0832842669859867, 0.18443032399333048], p0: &[0.8525998938423085, 0.5902488540970212, 0.10959987462949823, 0.19964837287896495], target: 5.192785402977891e-17 },
    CaseSpec { id: "shapes/pseudo_voigt/0/far", shape: 1, truth: &[1.1544350212283878, 0.5909127024451302, 0.08138709931814848, 0.7501432467397513, 0.08948698009894118], p0: &[1.5387219572715778, 0.6611636186226704, 0.04398735885479141, 0.3193482658799516, 0.09268521422629321], target: 5.2240917033213944e-17 },
    CaseSpec { id: "shapes/pseudo_voigt/1/far", shape: 1, truth: &[1.08621641918072, 0.42177311768827136, 0.09717183791502462, 0.6317296710915805, 0.10268372200547632], p0: &[1.6456731630445496, 0.2838411686728013, 0.09860085465517196, 0.682139071714235, 0.1210716234844004], target: 5.260344095691816e-17 },
    CaseSpec { id: "shapes/pseudo_voigt/2/far", shape: 1, truth: &[0.9314265403497808, 0.4198963638979955, 0.11685424960728968, 0.8267715200790065, 0.09752924552987684], p0: &[0.6265532992001077, 0.26089700746882744, 0.04791052270834119, 0.3534258530137842, 0.08645582403031352], target: 6.540546523626901e-17 },
    CaseSpec { id: "shapes/pseudo_voigt/3/far", shape: 1, truth: &[1.0166711722708768, 0.515811836353584, 0.09831644724723661, 0.6886771561999947, 0.11012568741065108], p0: &[0.7426638450980091, 0.2908653575446669, 0.04374152183833167, 0.9798763234217566, 0.12246665845331592], target: 5.3395892177520813e-17 },
    CaseSpec { id: "shapes/pseudo_voigt/4/far", shape: 1, truth: &[0.8183317971647518, 0.4317174795789509, 0.09118257072612897, 0.6336600445598679, 0.10193563956885077], p0: &[1.2321155095024963, 0.6803926797641936, 0.0705785673005789, 0.41290348276144745, 0.06097614983006224], target: 3.675178344809843e-17 },
    CaseSpec { id: "shapes/pseudo_voigt/5/far", shape: 1, truth: &[1.0512353860063137, 0.53619333963528, 0.08351349976842587, 0.7899000470851374, 0.11132266125772393], p0: &[1.1836642824048407, 0.41391856455940257, 0.05818949368293644, 0.7340238257861293, 0.12210485772455312], target: 5.2531253992447693e-17 },
    CaseSpec { id: "shapes/pseudo_voigt/6/far", shape: 1, truth: &[0.9469856262285518, 0.5927206802276576, 0.08023590543700121, 0.8156010851653496, 0.0800273619793055], p0: &[0.8427749949129474, 0.7948690625625056, 0.04700553438813505, 1.1032398252633717, 0.12223635483467454], target: 4.408489783195268e-17 },
    CaseSpec { id: "shapes/pseudo_voigt/7/far", shape: 1, truth: &[1.1430747402026231, 0.5479321906606787, 0.10605509252646708, 0.7059058062900556, 0.09580893118144752], p0: &[1.5725771878977906, 0.7522246572465644, 0.07150608670048833, 0.31427343537720503, 0.12037908814658609], target: 6.473928582266455e-17 },
    CaseSpec { id: "shapes/pseudo_voigt/8/far", shape: 1, truth: &[0.8799486513718865, 0.5992043581442131, 0.08036729780970653, 0.6243417547497174, 0.08168249589089992], p0: &[0.5966968801000098, 0.30630088170434794, 0.11568979038326073, 0.4333780296007582, 0.12025475681717385], target: 3.304316072788139e-17 },
    CaseSpec { id: "shapes/pseudo_voigt/9/far", shape: 1, truth: &[1.15131503984571, 0.525561842454052, 0.10415983282300639, 0.8262314111875286, 0.11024060407139796], p0: &[1.3421375127749933, 0.7023799269194164, 0.04631359495391287, 1.1756542283374374, 0.09934507946092809], target: 7.385734133512173e-17 },
    CaseSpec { id: "shapes/hill/9/far", shape: 2, truth: &[2.242582206671853, 2.7594285484312913, 0.3692805864963997, 0.11858756719927649], p0: &[3.2618459187835045, 4.138391854014749, 0.1799575258532014, 0.1303176650762707], target: 2.5529829273084593e-16 },
    CaseSpec { id: "shapes/chirp/0/far", shape: 3, truth: &[0.8966674388631729, 6.798020166379289, 17.163519356036588, 0.33934967976952857], p0: &[1.2221858058162982, 5.3125387314522134, 14.797902782168073, 0.23236269823288047], target: 4.1986641704668765e-17 },
    CaseSpec { id: "shapes/chirp/1/far", shape: 3, truth: &[1.0289469277406904, 8.509653436240994, 17.62013985865813, 0.2429076619813877], p0: &[1.5933616757097557, 9.83923788927983, 19.638937563866637, 0.2836260025066579], target: 5.38799241056243e-17 },
    CaseSpec { id: "shapes/chirp/4/far", shape: 3, truth: &[1.0253609359043008, 8.221859778343177, 21.722768261143706, 0.29096279007670084], p0: &[0.42435144675437675, 4.987631268437642, 10.55984794585694, 0.29518934804000013], target: 5.433564125584618e-17 },
    CaseSpec { id: "shapes/chirp/5/far", shape: 3, truth: &[1.0512284005314385, 6.433203026760023, 16.42712296890657, 0.27630496303148466], p0: &[1.3042563117422297, 4.859083545211788, 11.763281356260466, 0.1371133103159576], target: 5.62914370720388e-17 },
    CaseSpec { id: "shapes/chirp/6/far", shape: 3, truth: &[0.9395623749591936, 7.673822446808517, 22.071780588544584, 0.3291738856818252], p0: &[0.46381855779011916, 10.884007383784727, 13.599250967738485, 0.4086815983960188], target: 4.570939110636085e-17 },
    CaseSpec { id: "shapes/chirp/8/far", shape: 3, truth: &[0.9917658842207021, 7.637658963141779, 22.55183231048883, 0.31569709988933475], p0: &[0.8470986296487822, 10.169317815164856, 34.56963894704299, 0.4764507615436585], target: 5.0959737995791817e-17 },
    CaseSpec { id: "shapes/chirp/9/far", shape: 3, truth: &[0.8682734527176051, 6.593323127662655, 21.496850946524287, 0.2745861915397808], p0: &[1.2512851401403746, 7.779967379361634, 32.78406506736885, 0.31798815759591087], target: 3.8328634289987823e-17 },
    CaseSpec { id: "shapes/am_carrier/0/far", shape: 4, truth: &[0.921427987216327, 0.44881737688359813, 7.725938513779017, 48.111350633693355], p0: &[1.4704455420022633, 0.7058580595681727, 8.000794614136769, 74.38508905942746], target: 5.159534656684014e-17 },
    CaseSpec { id: "shapes/am_carrier/1/far", shape: 4, truth: &[0.942462179042577, 0.4559990918519498, 7.377630841966939, 44.55988427189049], p0: &[1.337379034589295, 0.282764214556356, 4.721324479518495, 56.18163076942767], target: 5.379126042294236e-17 },
    CaseSpec { id: "shapes/am_carrier/2/far", shape: 4, truth: &[1.100051956131035, 0.46436817197881075, 6.369112133453238, 33.719539019137656], p0: &[1.0867938435100537, 0.6668599456114636, 4.183010622285867, 50.76151480532615], target: 7.044798932321617e-17 },
    CaseSpec { id: "shapes/am_carrier/3/far", shape: 4, truth: &[1.0267383844072189, 0.3822981737283364, 7.228595310060101, 45.657734641821996], p0: &[1.195507182230596, 0.21833054241441976, 8.472365081086318, 24.653282614504285], target: 6.219641377996105e-17 },
    CaseSpec { id: "shapes/am_carrier/4/far", shape: 4, truth: &[0.9214099012079647, 0.3250556321918347, 6.96500454744612, 38.07020864232958], p0: &[0.5267576391463467, 0.34252963416929005, 9.081479456852788, 53.1524690170194], target: 4.695315721116034e-17 },
    CaseSpec { id: "shapes/am_carrier/5/far", shape: 4, truth: &[0.9888388452452576, 0.43377158734779525, 7.9333176956434865, 43.835383381376296], p0: &[0.8642585011771506, 0.6684729197108157, 5.161816417863076, 46.021273927836745], target: 5.907861014216066e-17 },
    CaseSpec { id: "shapes/am_carrier/6/far", shape: 4, truth: &[1.196487242677688, 0.4190071297249053, 6.1849500262989086, 48.547131281160965], p0: &[1.6543069666704724, 0.2781985272189896, 8.558887398200795, 21.52605141841053], target: 7.764405428889894e-17 },
    CaseSpec { id: "shapes/am_carrier/7/far", shape: 4, truth: &[1.1716629271675159, 0.3267509642856022, 8.227911563163577, 34.00853692363654], p0: &[1.3419891698694866, 0.3729586822569423, 8.792650482061672, 39.376127627174384], target: 7.820455116188827e-17 },
    CaseSpec { id: "shapes/am_carrier/8/far", shape: 4, truth: &[1.1872429612981172, 0.4792811596251147, 7.057388258608352, 34.305530238343465], p0: &[0.6145721577409665, 0.3947615868787276, 6.083555714476049, 54.74868972972893], target: 8.703623236574261e-17 },
    CaseSpec { id: "shapes/interaction/6/far", shape: 5, truth: &[1.7207261018213715, 1.8185695317937027, 0.876493863772776, 4.7627849396110085], p0: &[1.9420990049626767, 0.9535489254283986, 0.7176523133692111, 2.3962321615419286], target: 2.6342671628030313e-16 },
];

const PARAM_TOL: f64 = 1e-4;
const BASE_BUDGET_MS: f64 = 25.0;
const QUALITY_BUDGET_MS: f64 = 500.0;

// ------------------------------------------------------------ frontier ids

/// Read shapes ids from panel-v2.json's "frontier" array (naive scan: the
/// array spans from `"frontier": [` to the next top-level key
/// `"frontier_stc"`). Tries the manifest-relative path first, then the
/// cwd-relative path. Returns None if the file cannot be read/parsed.
fn read_frontier_shapes_ids() -> Option<Vec<String>> {
    let rel = "bench/panel/panel-v2.json";
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        let base = std::path::PathBuf::from(m);
        candidates.push(base.join("../../panel/panel-v2.json"));
    }
    candidates.push(std::path::PathBuf::from(rel));
    let text = candidates
        .iter()
        .find_map(|p| std::fs::read_to_string(p).ok())?;
    let start = text.find("\"frontier\"")?;
    let arr = text[start..].find('[')? + start;
    let end = text[arr..].find("\"frontier_stc\"").map(|e| arr + e)?;
    let seg = &text[arr..end];
    let mut ids = Vec::new();
    let bytes = seg.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            let j = match seg[i + 1..].find('"') {
                Some(j) => i + 1 + j,
                None => break,
            };
            let s = &seg[i + 1..j];
            if let Some(rest) = s.strip_prefix("shapes/") {
                ids.push(format!("shapes/{rest}"));
            }
            i = j + 1;
        } else {
            i += 1;
        }
    }
    Some(ids)
}

// ------------------------------------------------------------------- helpers

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s: Vec<f64> = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

/// Gate worker.py parameter_error: max_i |est-truth| / max(|truth|,1).
fn gate_rel_err(est: &[f64], truth: &[f64]) -> f64 {
    if est.len() != truth.len() || est.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    est.iter()
        .zip(truth)
        .map(|(a, t)| (a - t).abs() / t.abs().max(1.0))
        .fold(0.0f64, f64::max)
}

// ------------------------------------------------------------- orbit diagnost.

fn orbit_candidates(shape_idx: usize, t: &[f64]) -> Vec<Vec<f64>> {
    let two_pi = 2.0 * std::f64::consts::PI;
    match shape_idx {
        SHAPE_LORENTZIAN | SHAPE_PSEUDO_VOIGT => {
            let mut alt = t.to_vec();
            alt[2] = -alt[2];
            vec![t.to_vec(), alt]
        }
        SHAPE_HILL => vec![t.to_vec(), vec![-t[0], -t[1], t[2], t[0] + t[3]]],
        SHAPE_CHIRP => {
            let mut out = Vec::new();
            for neg in [false, true] {
                for pflip in [false, true] {
                    let base: Vec<f64> = if neg {
                        vec![-t[0], -t[1], -t[2], -t[3]]
                    } else {
                        t.to_vec()
                    };
                    let base = if pflip {
                        vec![-base[0], base[1], base[2], base[3] + std::f64::consts::PI]
                    } else {
                        base
                    };
                    for k in -2..=2 {
                        let mut c = base.clone();
                        c[3] += two_pi * k as f64;
                        out.push(c);
                    }
                }
            }
            out
        }
        SHAPE_AM_CARRIER => vec![
            t.to_vec(),
            vec![t[0], t[1], -t[2], t[3]],
            vec![-t[0], t[1], t[2], -t[3]],
            vec![-t[0], t[1], -t[2], -t[3]],
        ],
        SHAPE_INTERACTION => {
            vec![t.to_vec(), vec![t[0], t[1], -t[2], -t[3]]]
        }
        _ => vec![t.to_vec()],
    }
}

fn orbit_abs_err(shape_idx: usize, est: &[f64], truth: &[f64]) -> f64 {
    if est.iter().any(|v| !v.is_finite()) || est.len() != truth.len() {
        return f64::INFINITY;
    }
    orbit_candidates(shape_idx, truth)
        .iter()
        .map(|cand| {
            est.iter()
                .zip(cand)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max)
        })
        .fold(f64::INFINITY, f64::min)
}

// ------------------------------------------------------------------- fitting

struct Rec {
    wall_ms: f64, // fit wall (+ estimator time for the structural arm)
    fit_wall_ms: f64,
    est_ms: f64,
    loss: f64,
    status: String,
    steps: usize,
    gate_rel: f64,
    orbit_abs: f64,
    solved: bool, // gate definition (status finished + loss + param tol)
    loss_perr_ok: bool, // loss + param tol, regardless of status
    orbit_solved: bool, // diagnostic: finished + loss + orbit-abs err <= tol
}

fn make_rec(
    wall_ms: f64,
    fit_wall_ms: f64,
    est_ms: f64,
    loss: f64,
    status: &str,
    steps: usize,
    params: &[f64],
    truth: &[f64],
    shape_idx: usize,
    target: f64,
) -> Rec {
    let gate_rel = gate_rel_err(params, truth);
    let orbit_abs = orbit_abs_err(shape_idx, params, truth);
    let finished = status == "converged" || status == "stalled";
    let loss_perr_ok = loss.is_finite() && loss <= target && gate_rel <= PARAM_TOL;
    Rec {
        wall_ms,
        fit_wall_ms,
        est_ms,
        loss,
        status: status.to_string(),
        steps,
        gate_rel,
        orbit_abs,
        solved: finished && loss_perr_ok,
        loss_perr_ok,
        orbit_solved: finished && loss.is_finite() && loss <= target && orbit_abs <= PARAM_TOL,
    }
}

fn run_fit(
    model: &Model,
    xcols: &[Vec<f64>],
    y: &[f64],
    start: &[f64],
    budget_ms: f64,
    est_ms: f64,
    truth: &[f64],
    shape_idx: usize,
    target: f64,
) -> Rec {
    let opts = FitOptions { budget_ms, ..Default::default() };
    let data = Data {
        x: xcols.to_vec(),
        y: y.to_vec(),
        w: None,
        p0: Some(start.to_vec()),
    };
    let t0 = Instant::now();
    match model.fit(data, &opts) {
        Ok(r) => {
            let fit_wall = t0.elapsed().as_secs_f64() * 1e3;
            make_rec(
                fit_wall + est_ms,
                fit_wall,
                est_ms,
                r.loss,
                r.status,
                r.steps,
                &r.params,
                truth,
                shape_idx,
                target,
            )
        }
        Err(_) => make_rec(
            t0.elapsed().as_secs_f64() * 1e3 + est_ms,
            t0.elapsed().as_secs_f64() * 1e3,
            est_ms,
            f64::INFINITY,
            "failure",
            0,
            &[],
            truth,
            shape_idx,
            target,
        ),
    }
}

fn failure_rec(est_ms: f64, truth: &[f64], shape_idx: usize, target: f64) -> Rec {
    make_rec(est_ms, 0.0, est_ms, f64::INFINITY, "failure", 0, &[], truth, shape_idx, target)
}

// ------------------------------------------- ESPRIT (copied from shapesprof.rs)
// Verbatim copy of solve_ls_eps/solve_ls/sin_amps/esprit_freqs/
// am_esprit_start from shapesprof.rs (which copied/adapted spectral.rs with
// the freq window widened to [0.2, 90.5] for am_carrier sidebands).

fn solve_ls_eps(a: &DMatrix<f64>, b: &[f64], eps_rel: f64) -> Vec<f64> {
    let n = a.ncols();
    let svd = a.clone().svd(true, true);
    let smax = svd.singular_values.iter().cloned().fold(0.0f64, f64::max);
    let bv = DVector::from_vec(b.to_vec());
    match svd.solve(&bv, smax * eps_rel) {
        Ok(x) => x.iter().copied().collect(),
        Err(_) => vec![0.0; n],
    }
}

fn solve_ls(a: &DMatrix<f64>, b: &[f64]) -> Vec<f64> {
    solve_ls_eps(a, b, 1e-13)
}

fn sin_amps(x: &[f64], y: &[f64], freqs: &[f64]) -> Vec<f64> {
    let m = x.len();
    let mut a = DMatrix::<f64>::zeros(m, freqs.len().max(1));
    for (j, &w) in freqs.iter().enumerate() {
        for i in 0..m {
            a[(i, j)] = (w * x[i]).sin();
        }
    }
    solve_ls_eps(&a, y, 1e-13)
}

/// ESPRIT freqs for K sinusoids on a uniform grid; window (0.2, 90.5).
fn esprit_freqs(x: &[f64], y: &[f64], k: usize) -> Vec<f64> {
    const W_LO: f64 = 0.2;
    const W_HI: f64 = 90.0;
    let m = y.len();
    let ord = 2 * k;
    let h = if m > 1 { x[1] - x[0] } else { 1.0 };
    let fill_freqs = |have: &[f64]| -> Vec<f64> {
        let mut out = have.to_vec();
        let cand: Vec<f64> = (0..60).map(|i| W_LO + (W_HI - W_LO) * i as f64 / 59.0).collect();
        while out.len() < k {
            let mut best_c = cand[0];
            let mut best_d = f64::NEG_INFINITY;
            for &cv in &cand {
                let d = out.iter().map(|&r| (cv - r).abs()).fold(f64::INFINITY, f64::min);
                if d > best_d {
                    best_d = d;
                    best_c = cv;
                }
            }
            out.push(best_c);
        }
        out
    };
    if m < ord + 2 || !(h > 0.0) {
        return fill_freqs(&[]);
    }
    let l = m / 2;
    let cols = m - l + 1;
    let mut hank = DMatrix::<f64>::zeros(l, cols);
    for i in 0..l {
        for j in 0..cols {
            hank[(i, j)] = y[i + j];
        }
    }
    let svd = hank.svd(true, false);
    let u = match &svd.u {
        Some(u) => u.clone(),
        None => return fill_freqs(&[]),
    };
    let uk: DMatrix<f64> = u.view((0, 0), (l, ord)).clone_owned();
    let u1: DMatrix<f64> = uk.view((0, 0), (l - 1, ord)).clone_owned();
    let u2: DMatrix<f64> = uk.view((1, 0), (l - 1, ord)).clone_owned();
    let mut phi = DMatrix::<f64>::zeros(ord, ord);
    for j in 0..ord {
        let col: Vec<f64> = u2.column(j).iter().copied().collect();
        let sol = solve_ls(&u1, &col);
        for i in 0..ord {
            phi[(i, j)] = sol[i];
        }
    }
    let eig = phi.complex_eigenvalues();
    let mut freqs: Vec<f64> = Vec::new();
    for z in &eig {
        let ang = z.im.atan2(z.re);
        let f = ang / h;
        if ang > 1e-9 && (z.norm() - 1.0).abs() < 0.25 && (W_LO..W_HI + 0.5).contains(&f) {
            freqs.push(f);
        }
    }
    freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if freqs.len() > k {
        freqs.truncate(k);
    }
    fill_freqs(&freqs)
}

/// am_carrier spectral start: ESPRIT K=3 -> freqs {d-c, d, d+c}; carrier is
/// the component with max |amp| in the joint sin amplitude solve; sideband
/// amps are a*b/2, carrier amp is a. Returns p0 = [a, b, c, d].
fn am_esprit_start(x: &[f64], y: &[f64]) -> Vec<f64> {
    let freqs = esprit_freqs(x, y, 3);
    let amps = sin_amps(x, y, &freqs);
    let mut pairs: Vec<(f64, f64)> = amps.into_iter().zip(freqs).collect();
    pairs.sort_by(|p, q| p.1.partial_cmp(&q.1).unwrap());
    if pairs.len() < 3 {
        return vec![1.0, 0.4, 7.0, 41.0];
    }
    let ci = (0..pairs.len())
        .max_by(|&i, &j| pairs[i].0.abs().partial_cmp(&pairs[j].0.abs()).unwrap())
        .unwrap();
    let (a_est, d_est) = pairs[ci];
    let others: Vec<(f64, f64)> = pairs
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != ci)
        .map(|(_, p)| *p)
        .collect();
    let c_est = others.iter().map(|p| (p.1 - d_est).abs()).sum::<f64>() / others.len() as f64;
    let b_est = if a_est.abs() > 1e-12 {
        others.iter().map(|p| p.0).sum::<f64>() / a_est
    } else {
        0.4
    };
    vec![a_est, b_est, c_est.max(0.05), d_est]
}

// ------------------------------------------------------- chirp phase estimator
// Verbatim copy of chirp_phase_start from shapesprof.rs.

/// Chirp spectral-style start: amplitude from max|y|; sign(cos) from the
/// finite-difference derivative sign (two trials for the phase direction);
/// atan2(sin,cos) unwrap; quadratic LS for [d,b,c]; amplitude LS refit;
/// d wrapped to (-pi,pi]. Returns p0 = [a,b,c,d].
fn chirp_phase_start(x: &[f64], y: &[f64]) -> Vec<f64> {
    let m = x.len();
    let a0 = y.iter().cloned().fold(0.0f64, f64::max);
    let a0 = if a0 > 0.0 { a0 } else { 1.0 };
    // central-difference derivative signs
    let mut dsign = vec![0.0f64; m];
    for i in 0..m {
        let (hi, lo) = if i == 0 {
            (1, 0)
        } else if i + 1 == m {
            (m - 1, m - 2)
        } else {
            (i + 1, i - 1)
        };
        let d = (y[hi] - y[lo]) / (x[hi] - x[lo]);
        dsign[i] = if d > 0.0 { 1.0 } else if d < 0.0 { -1.0 } else { 0.0 };
    }
    let mut best: Option<(f64, Vec<f64>)> = None; // (rms, [d,b,c])
    for s in [1.0f64, -1.0] {
        let mut theta = vec![0.0f64; m];
        let mut prev_raw = 0.0f64;
        let mut acc = 0.0f64;
        for i in 0..m {
            let u = (y[i] / a0).clamp(-1.0, 1.0);
            let cos_est = s * dsign[i] * (1.0 - u * u).max(0.0).sqrt();
            let raw = u.atan2(cos_est); // atan2(sin=u, cos=cos_est)
            if i == 0 {
                acc = raw;
            } else {
                let mut diff = raw - prev_raw;
                while diff > std::f64::consts::PI {
                    diff -= 2.0 * std::f64::consts::PI;
                }
                while diff <= -std::f64::consts::PI {
                    diff += 2.0 * std::f64::consts::PI;
                }
                acc += diff;
            }
            prev_raw = raw;
            theta[i] = acc;
        }
        let mut design = DMatrix::<f64>::zeros(m, 3);
        for i in 0..m {
            design[(i, 0)] = 1.0;
            design[(i, 1)] = x[i];
            design[(i, 2)] = x[i] * x[i];
        }
        let coef = solve_ls(&design, &theta);
        let rms = theta
            .iter()
            .enumerate()
            .map(|(i, &th)| {
                let fit = coef[0] + coef[1] * x[i] + coef[2] * x[i] * x[i];
                (th - fit) * (th - fit)
            })
            .sum::<f64>()
            / m as f64;
        let replace = match &best {
            None => true,
            Some((br, _)) => rms < *br,
        };
        if replace {
            best = Some((rms.sqrt(), coef));
        }
    }
    let (_, coef) = best.unwrap();
    // amplitude refit given fitted phase
    let (mut ss, mut sy) = (0.0f64, 0.0f64);
    for i in 0..m {
        let ph = coef[0] + coef[1] * x[i] + coef[2] * x[i] * x[i];
        let sn = ph.sin();
        ss += sn * sn;
        sy += y[i] * sn;
    }
    let a_est = if ss > 0.0 { sy / ss } else { a0 };
    let mut d_est = coef[0];
    let two_pi = 2.0 * std::f64::consts::PI;
    d_est -= two_pi * (d_est / two_pi).round();
    vec![a_est, coef[1], coef[2], d_est]
}

// ---------------------------------------------- peak + varpro estimators
// pv_amps_sse / pv_peak_start verbatim from shapesprof.rs; the lorentzian
// pair is the same construction with the gauss basis removed (2 amps).

/// pseudo_voigt variable-projection LS: amps [a,d,e] and SSE given (b,c),
/// via the 3x3 Gram system of [gauss(b,c), lorentz(b,c), 1].
fn pv_amps_sse(x: &[f64], y: &[f64], b: f64, c: f64) -> (Vec<f64>, f64) {
    let ln2 = std::f64::consts::LN_2;
    let mut gram = [[0.0f64; 3]; 3];
    let mut rhs = [0.0f64; 3];
    let (mut g, mut l) = (vec![0.0; x.len()], vec![0.0; x.len()]);
    for i in 0..x.len() {
        let u = (x[i] - b) / c;
        g[i] = (-ln2 * u * u).exp();
        l[i] = 1.0 / (1.0 + u * u);
        let basis = [g[i], l[i], 1.0];
        for r in 0..3 {
            rhs[r] += basis[r] * y[i];
            for cc in 0..3 {
                gram[r][cc] += basis[r] * basis[cc];
            }
        }
    }
    let gm = DMatrix::from_fn(3, 3, |r, cc| gram[r][cc]);
    let bv = DVector::from_vec(rhs.to_vec());
    let amps: Vec<f64> = match gm.clone().lu().solve(&bv) {
        Some(sol) => sol.iter().copied().collect(),
        None => vec![0.0; 3],
    };
    let sse: f64 = (0..x.len())
        .map(|i| {
            let r = amps[0] * g[i] + amps[1] * l[i] + amps[2] - y[i];
            r * r
        })
        .sum();
    (amps, sse)
}

/// pseudo_voigt structural start: b from the peak (parabolic-refined),
/// c from the half-height crossing distance (both terms halve at |x-b|=c),
/// (a,d,e) by LS, then pattern search on (b,c) with LS amplitudes.
/// Returns p0 = [a,b,c,d,e].
fn pv_peak_start(x: &[f64], y: &[f64]) -> Vec<f64> {
    let m = x.len();
    let ipk = (0..m).max_by(|&i, &j| y[i].partial_cmp(&y[j]).unwrap()).unwrap_or(0);
    let h = if m > 1 { x[1] - x[0] } else { 0.01 };
    let mut b0 = x[ipk];
    if ipk > 0 && ipk + 1 < m {
        let den = y[ipk - 1] - 2.0 * y[ipk] + y[ipk + 1];
        if den < 0.0 {
            let off = 0.5 * (y[ipk - 1] - y[ipk + 1]) / den;
            if off.is_finite() && off.abs() <= 1.0 {
                b0 += off * h;
            }
        }
    }
    let e0 = 0.5 * (y[0] + y[m - 1]);
    let half = e0 + 0.5 * (y[ipk] - e0);
    let crossing = |dir: isize| -> Option<f64> {
        let mut i = ipk as isize;
        while i > 0 && i < m as isize - 1 {
            let j = (i + dir) as usize;
            let (i0, i1) = if dir < 0 { (j, i as usize) } else { (i as usize, j) };
            if (y[i0] - half) * (y[i1] - half) <= 0.0 && y[i0] != y[i1] {
                let t = (half - y[i0]) / (y[i1] - y[i0]);
                return Some(x[i0] + t * (x[i1] - x[i0]));
            }
            i += dir;
        }
        None
    };
    let mut dists: Vec<f64> = Vec::new();
    if let Some(xl) = crossing(-1) {
        dists.push(b0 - xl);
    }
    if let Some(xr) = crossing(1) {
        dists.push(xr - b0);
    }
    let mut c0 = if dists.is_empty() {
        0.1
    } else {
        dists.iter().sum::<f64>() / dists.len() as f64
    };
    if !(c0 > 0.001 && c0.is_finite()) {
        c0 = 0.1;
    }
    // pattern search on (b,c) with LS amps
    let (mut amps, mut best_sse) = pv_amps_sse(x, y, b0, c0);
    let (mut sb, mut sc) = (0.02f64, 0.02f64);
    let mut iter = 0;
    while (sb > 1e-6 || sc > 1e-6) && iter < 500 {
        iter += 1;
        let mut improved = false;
        for (db, dc) in [(sb, 0.0), (-sb, 0.0), (0.0, sc), (0.0, -sc)] {
            let (nb, nc) = (b0 + db, c0 + dc);
            if nc <= 0.002 || !nb.is_finite() {
                continue;
            }
            let (na, ns) = pv_amps_sse(x, y, nb, nc);
            if ns < best_sse {
                b0 = nb;
                c0 = nc;
                amps = na;
                best_sse = ns;
                improved = true;
            }
        }
        if !improved {
            sb *= 0.5;
            sc *= 0.5;
        }
    }
    vec![amps[0], b0, c0, amps[1], amps[2]]
}

/// lorentzian variable-projection LS: amps [a,d] and SSE given (b,c),
/// via the 2x2 Gram system of [lorentz(b,c), 1].
fn lor_amps_sse(x: &[f64], y: &[f64], b: f64, c: f64) -> (Vec<f64>, f64) {
    let mut gram = [[0.0f64; 2]; 2];
    let mut rhs = [0.0f64; 2];
    let mut l = vec![0.0; x.len()];
    for i in 0..x.len() {
        let u = (x[i] - b) / c;
        l[i] = 1.0 / (1.0 + u * u);
        let basis = [l[i], 1.0];
        for r in 0..2 {
            rhs[r] += basis[r] * y[i];
            for cc in 0..2 {
                gram[r][cc] += basis[r] * basis[cc];
            }
        }
    }
    let gm = DMatrix::from_fn(2, 2, |r, cc| gram[r][cc]);
    let bv = DVector::from_vec(rhs.to_vec());
    let amps: Vec<f64> = match gm.clone().lu().solve(&bv) {
        Some(sol) => sol.iter().copied().collect(),
        None => vec![0.0; 2],
    };
    let sse: f64 = (0..x.len())
        .map(|i| {
            let r = amps[0] * l[i] + amps[1] - y[i];
            r * r
        })
        .sum();
    (amps, sse)
}

/// lorentzian structural start (pv_peak_start adapted): b from the peak
/// (parabolic-refined), c from the half-height crossing distance (the
/// lorentz term halves exactly at |x-b|=c), (a,d) by LS, then pattern
/// search on (b,c) with LS amplitudes. Returns p0 = [a,b,c,d].
fn lorentz_peak_start(x: &[f64], y: &[f64]) -> Vec<f64> {
    let m = x.len();
    let ipk = (0..m).max_by(|&i, &j| y[i].partial_cmp(&y[j]).unwrap()).unwrap_or(0);
    let h = if m > 1 { x[1] - x[0] } else { 0.01 };
    let mut b0 = x[ipk];
    if ipk > 0 && ipk + 1 < m {
        let den = y[ipk - 1] - 2.0 * y[ipk] + y[ipk + 1];
        if den < 0.0 {
            let off = 0.5 * (y[ipk - 1] - y[ipk + 1]) / den;
            if off.is_finite() && off.abs() <= 1.0 {
                b0 += off * h;
            }
        }
    }
    let d0 = 0.5 * (y[0] + y[m - 1]);
    let half = d0 + 0.5 * (y[ipk] - d0);
    let crossing = |dir: isize| -> Option<f64> {
        let mut i = ipk as isize;
        while i > 0 && i < m as isize - 1 {
            let j = (i + dir) as usize;
            let (i0, i1) = if dir < 0 { (j, i as usize) } else { (i as usize, j) };
            if (y[i0] - half) * (y[i1] - half) <= 0.0 && y[i0] != y[i1] {
                let t = (half - y[i0]) / (y[i1] - y[i0]);
                return Some(x[i0] + t * (x[i1] - x[i0]));
            }
            i += dir;
        }
        None
    };
    let mut dists: Vec<f64> = Vec::new();
    if let Some(xl) = crossing(-1) {
        dists.push(b0 - xl);
    }
    if let Some(xr) = crossing(1) {
        dists.push(xr - b0);
    }
    let mut c0 = if dists.is_empty() {
        0.08
    } else {
        dists.iter().sum::<f64>() / dists.len() as f64
    };
    if !(c0 > 0.001 && c0.is_finite()) {
        c0 = 0.08;
    }
    // pattern search on (b,c) with LS amps
    let (mut amps, mut best_sse) = lor_amps_sse(x, y, b0, c0);
    let (mut sb, mut sc) = (0.02f64, 0.01f64);
    let mut iter = 0;
    while (sb > 1e-6 || sc > 1e-6) && iter < 500 {
        iter += 1;
        let mut improved = false;
        for (db, dc) in [(sb, 0.0), (-sb, 0.0), (0.0, sc), (0.0, -sc)] {
            let (nb, nc) = (b0 + db, c0 + dc);
            if nc <= 0.002 || !nb.is_finite() {
                continue;
            }
            let (na, ns) = lor_amps_sse(x, y, nb, nc);
            if ns < best_sse {
                b0 = nb;
                c0 = nc;
                amps = na;
                best_sse = ns;
                improved = true;
            }
        }
        if !improved {
            sb *= 0.5;
            sc *= 0.5;
        }
    }
    vec![amps[0], b0, c0, amps[1]]
}

/// Structural start dispatch by shape; None where no lever exists.
fn structural_start(shape_idx: usize, x: &[f64], y: &[f64]) -> Option<Vec<f64>> {
    match shape_idx {
        SHAPE_LORENTZIAN => Some(lorentz_peak_start(x, y)),
        SHAPE_PSEUDO_VOIGT => Some(pv_peak_start(x, y)),
        SHAPE_CHIRP => Some(chirp_phase_start(x, y)),
        SHAPE_AM_CARRIER => Some(am_esprit_start(x, y)),
        _ => None,
    }
}

// ---------------------------------------------------------------------- main

struct CaseOut {
    id: &'static str,
    shape: usize,
    base25: Rec,
    base500: Rec,
    strukt: Option<Rec>,
    struct_est_gate_rel: Option<f64>,
}

fn yn(b: bool) -> &'static str {
    if b { "Y" } else { "-" }
}

fn main() {
    println!("== shapes frontier: structural-start rescue test ==");
    println!("gate: S counts panel+frontier (quality solved); frontier never timed for speed.");
    println!("solved = status converged/stalled AND loss<=target_loss AND gate rel param err<=1e-4 (tol, workload _suite).");
    println!("arms per case: base@25ms, base@500ms (quality ceiling), structural@25ms (est. time included in wall). Best@25 = base25|struct25.\n");

    // Frontier ids from panel-v2.json (runtime read; embedded CASES are the
    // workload rows for exactly those ids).
    let file_ids = read_frontier_shapes_ids();
    let frontier_set: Option<HashSet<String>> = file_ids.as_ref().map(|v| v.iter().cloned().collect());
    match &file_ids {
        Some(ids) => {
            println!("panel-v2.json frontier shapes ids ({}):", ids.len());
            for id in ids {
                println!("  {id}");
            }
        }
        None => {
            println!("WARNING: could not read bench/panel/panel-v2.json; using embedded frontier case list only.");
        }
    }
    let cases: Vec<&CaseSpec> = CASES
        .iter()
        .filter(|c| match &frontier_set {
            Some(set) => set.contains(c.id),
            None => true,
        })
        .collect();
    if let Some(ids) = &file_ids {
        let listed: HashSet<&str> = cases.iter().map(|c| c.id).collect();
        for id in ids {
            if !listed.contains(id.as_str()) {
                println!("WARNING: panel frontier id {id} has no embedded workload case (skipped)");
            }
        }
    }
    println!("\nfrontier shapes cases to fit: {}\n", cases.len());

    // Compile one model per shape (gate expr + variables).
    let models: Vec<Model> = SHAPES
        .iter()
        .map(|sh| {
            let vars: Vec<String> = sh.vars.iter().map(|s| s.to_string()).collect();
            compile(sh.expr, &vars, None).unwrap()
        })
        .collect();

    let mut outs: Vec<CaseOut> = Vec::new();
    let mut warmed: HashSet<usize> = HashSet::new();

    for case in &cases {
        let sh = &SHAPES[case.shape];
        let model = &models[case.shape];
        let m = 128usize;
        let xcols: Vec<Vec<f64>> = if case.shape == SHAPE_INTERACTION {
            INTERACTION6_X.iter().map(|c| c.to_vec()).collect()
        } else {
            vec![linspace(m, 0.01, 1.0)]
        };
        // y = f(truth) through the tape (Problem with y=0: residual out = f).
        let mut prob0 = Problem::new(model, xcols.clone(), vec![0.0; m], None).unwrap();
        let mut y = vec![0.0; m];
        prob0.residual(case.truth, &mut y);
        // sanity: truth loss on the generated data must be ~0 (exactly 0 here).
        let mut prob1 = Problem::new(model, xcols.clone(), y.clone(), None).unwrap();
        let mut buf = vec![0.0; m];
        let sse = prob1.residual(case.truth, &mut buf);
        let truth_loss = prob1.loss(sse);
        if !(truth_loss <= 1e-24) {
            println!("WARNING {} truth_loss {:.2e} (expected ~0)", case.id, truth_loss);
        }

        // Untimed warmup fit per shape (first case only), like gate `warm`.
        if warmed.insert(case.shape) {
            let _ = run_fit(
                model,
                &xcols,
                &y,
                case.p0,
                BASE_BUDGET_MS,
                0.0,
                case.truth,
                case.shape,
                case.target,
            );
        }

        let base25 = run_fit(
            model,
            &xcols,
            &y,
            case.p0,
            BASE_BUDGET_MS,
            0.0,
            case.truth,
            case.shape,
            case.target,
        );
        let base500 = run_fit(
            model,
            &xcols,
            &y,
            case.p0,
            QUALITY_BUDGET_MS,
            0.0,
            case.truth,
            case.shape,
            case.target,
        );

        // Structural arm (1-var shapes only; estimators assume uniform grid).
        // timed_structural returns (None, None) for shapes with no lever.
        let (strukt, est_gate_rel) = if sh.vars.len() == 1 {
            timed_structural(model, &xcols, &y, case, sh.name)
        } else {
            (None, None)
        };

        println!(
            "{:<34} tgt {:9.2e} | base25 loss {:10.2e} {:<10} wall {:7.2} gerr {:8.1e} solv {} | base500 loss {:10.2e} {:<10} wall {:7.2} gerr {:8.1e} solv {}",
            case.id,
            case.target,
            base25.loss,
            base25.status,
            base25.wall_ms,
            base25.gate_rel,
            yn(base25.solved),
            base500.loss,
            base500.status,
            base500.wall_ms,
            base500.gate_rel,
            yn(base500.solved),
        );
        match &strukt {
            Some(s) => println!(
                "{:<34}   struct  loss {:10.2e} {:<10} wall {:7.2} (est {:6.3} + fit {:7.2}) steps {:<6} gerr {:8.1e} oerr {:8.1e} solv {} | est_p0_gerr {:8.1e}",
                "",
                s.loss,
                s.status,
                s.wall_ms,
                s.est_ms,
                s.fit_wall_ms,
                s.steps,
                s.gate_rel,
                s.orbit_abs,
                yn(s.solved),
                est_gate_rel.unwrap_or(f64::NAN),
            ),
            None => println!(
                "{:<34}   struct  n/a (no structural lever for {})",
                "",
                sh.name
            ),
        }
        // loss+perr without finished status (diagnostic divergence from gate)
        for (label, r) in [("base25", &base25), ("base500", &base500)] {
            if r.loss_perr_ok && !r.solved {
                println!(
                    "{:<34}   NOTE {} meets loss+param tol but status={} (gate solved requires converged/stalled)",
                    "",
                    label,
                    r.status
                );
            }
        }
        if let Some(s) = &strukt {
            if s.loss_perr_ok && !s.solved {
                println!(
                    "{:<34}   NOTE struct meets loss+param tol but status={} (gate solved requires converged/stalled)",
                    "",
                    s.status
                );
            }
            if s.orbit_abs <= PARAM_TOL && s.loss <= case.target && !s.solved {
                println!(
                    "{:<34}   NOTE struct passes orbit-err+loss but not gate rel-err (gerr {:.2e})",
                    "",
                    s.gate_rel
                );
            }
        }

        outs.push(CaseOut {
            id: case.id,
            shape: case.shape,
            base25,
            base500,
            strukt,
            struct_est_gate_rel: est_gate_rel,
        });
    }

    // ------------------------------------------------------------- summary
    let n = outs.len();
    let lever_n = outs.iter().filter(|o| o.strukt.is_some()).count();
    let s_base25 = outs.iter().filter(|o| o.base25.solved).count();
    let s_base500 = outs.iter().filter(|o| o.base500.solved).count();
    let s_struct = outs.iter().filter(|o| o.strukt.as_ref().is_some_and(|s| s.solved)).count();
    let s_best25 = outs
        .iter()
        .filter(|o| o.base25.solved || o.strukt.as_ref().is_some_and(|s| s.solved))
        .count();

    let rescues25: Vec<&CaseOut> = outs
        .iter()
        .filter(|o| !o.base25.solved && o.strukt.as_ref().is_some_and(|s| s.solved))
        .collect();
    let rescues_quality: Vec<&CaseOut> = outs
        .iter()
        .filter(|o| !o.base500.solved && o.strukt.as_ref().is_some_and(|s| s.solved))
        .collect();
    let struct_regressions: Vec<&str> = outs
        .iter()
        .filter(|o| o.base25.solved && o.strukt.as_ref().is_some_and(|s| !s.solved))
        .map(|o| o.id)
        .collect();

    let ttt25: Vec<f64> = rescues25.iter().map(|o| o.strukt.as_ref().unwrap().wall_ms).collect();
    let tttq: Vec<f64> = rescues_quality.iter().map(|o| o.strukt.as_ref().unwrap().wall_ms).collect();
    let est_times: Vec<f64> = outs.iter().filter_map(|o| o.strukt.as_ref().map(|s| s.est_ms)).collect();

    println!("\n== SUMMARY (class: shapes frontier cases, {}) ==", n);
    println!(
        "lever cases {} (lorentzian/pseudo_voigt/chirp/am_carrier); no-lever {} (hill/interaction)",
        lever_n,
        n - lever_n
    );
    println!("S base@25ms        : {}/{}", s_base25, n);
    println!("S base@500ms       : {}/{}  (quality-budget ceiling, plain start)", s_base500, n);
    println!("S struct@25ms      : {}/{}  ({} lever cases, structural start)", s_struct, lever_n, lever_n);
    println!("S best@25ms        : {}/{}  (base25 OR struct25, per-case keep-best)", s_best25, n);
    println!(
        "S delta @25ms (best25-base25): {:+}  rescues: [{}]",
        s_best25 as i64 - s_base25 as i64,
        rescues25.iter().map(|o| o.id).collect::<Vec<_>>().join(", ")
    );
    println!(
        "S delta vs quality (struct solves beyond base@500): {:+}  [{}]",
        s_struct as i64 - s_base500 as i64,
        rescues_quality.iter().map(|o| o.id).collect::<Vec<_>>().join(", ")
    );
    println!(
        "struct-only regressions (base25 solved, struct not; keep-best retains): [{}]",
        struct_regressions.join(", ")
    );
    // Orbit-aware diagnostic counts (shapesprof.rs gate definition): same but
    // param err is min over the symmetry orbit, absolute (not gate-relative).
    let o_base25 = outs.iter().filter(|o| o.base25.orbit_solved).count();
    let o_base500 = outs.iter().filter(|o| o.base500.orbit_solved).count();
    let o_struct = outs.iter().filter(|o| o.strukt.as_ref().is_some_and(|s| s.orbit_solved)).count();
    let o_best25 = outs
        .iter()
        .filter(|o| o.base25.orbit_solved || o.strukt.as_ref().is_some_and(|s| s.orbit_solved))
        .count();
    let o_rescues: Vec<&str> = outs
        .iter()
        .filter(|o| !o.base25.orbit_solved && o.strukt.as_ref().is_some_and(|s| s.orbit_solved))
        .map(|o| o.id)
        .collect();
    println!("[orbit-aware diagnostic] S base25 {}/{} base500 {}/{} struct {}/{} best25 {}/{} delta@25 {:+}", o_base25, n, o_base500, n, o_struct, lever_n, o_best25, n, o_best25 as i64 - o_base25 as i64);
    println!("[orbit-aware diagnostic] rescues@25: [{}]", o_rescues.join(", "));
    println!(
        "median time-to-target on newly solved (@25 rescues, struct wall incl estimator): {} ms (n={})",
        if ttt25.is_empty() { "n/a".to_string() } else { format!("{:.3}", median(&ttt25)) },
        ttt25.len()
    );
    println!(
        "median time-to-target on quality rescues (wall incl estimator): {} ms (n={})",
        if tttq.is_empty() { "n/a".to_string() } else { format!("{:.3}", median(&tttq)) },
        tttq.len()
    );
    println!(
        "median estimator time: {:.3} ms (n={})",
        median(&est_times),
        est_times.len()
    );
    for sh in SHAPES {
        let idx = SHAPES.iter().position(|s| s.name == sh.name).unwrap();
        let sub: Vec<&CaseOut> = outs.iter().filter(|o| o.shape == idx).collect();
        if sub.is_empty() {
            continue;
        }
        let b25 = sub.iter().filter(|o| o.base25.solved).count();
        let b500 = sub.iter().filter(|o| o.base500.solved).count();
        let (st, lv) = sub
            .iter()
            .fold((0usize, 0usize), |(a, b), o| match &o.strukt {
                Some(s) => (a + usize::from(s.solved), b + 1),
                None => (a, b),
            });
        println!(
            "  {:<18} n={:<3} base25 {}/{} base500 {}/{} struct {}/{}",
            sh.name,
            sub.len(),
            b25,
            sub.len(),
            b500,
            sub.len(),
            st,
            lv
        );
    }
    println!("\n2x criterion: class=\"shapes frontier cases\"; metric = S rescue count (above) + median time-to-target on newly solved (above).");
    println!("Verdict input: gate-relevant rescue = struct@25 solves a case plain base@500 does not (list above, S delta vs quality).");
}

/// Timed structural arm: run the estimator once (timed), then one fit at
/// 25 ms from the estimated start. Returns (rec, estimator-start gate rel err).
/// On estimator panic / non-finite / wrong-length start: failure record.
fn timed_structural(
    model: &Model,
    xcols: &[Vec<f64>],
    y: &[f64],
    case: &CaseSpec,
    _shape_name: &str,
) -> (Option<Rec>, Option<f64>) {
    let t0 = Instant::now();
    let est = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        structural_start(case.shape, &xcols[0], y)
    }));
    let est_ms = t0.elapsed().as_secs_f64() * 1e3;
    let p0s = match est {
        Ok(Some(p)) => p,
        Ok(None) => return (None, None),
        Err(_) => return (Some(failure_rec(est_ms, case.truth, case.shape, case.target)), None),
    };
    if p0s.len() != case.truth.len() || p0s.iter().any(|v| !v.is_finite()) {
        return (Some(failure_rec(est_ms, case.truth, case.shape, case.target)), None);
    }
    let est_gerr = gate_rel_err(&p0s, case.truth);
    let rec = run_fit(
        model,
        xcols,
        y,
        &p0s,
        BASE_BUDGET_MS,
        est_ms,
        case.truth,
        case.shape,
        case.target,
    );
    (Some(rec), Some(est_gerr))
}

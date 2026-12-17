# Demo datasets

To try a model on something other than photometry,
{func}`~lazy.datasets.load_dataset` loads a regression or classification
benchmark by name. The
data are downloaded on first use and cached under
{func}`~lazy.datasets.data_home`, so later calls need no network. It returns a
{class}`~lazy.datasets.Dataset` holding the features as a
{class}`pandas.DataFrame` (as the source gives them, with categorical columns
keeping the `category` dtype), the target as a float64 array for regression or
an unordered {class}`pandas.Categorical` of labels for classification, and the
source, license and citation of the data. With `return_X_y=True` it returns
only the features and the target. The one change to the features is that
categorical columns with a natural order are ordered from worst to best, so
that `.cat.codes` gives integers that keep their order. For `diamonds` these
are the cut (Fair to Ideal), the color (J to D) and the clarity (I1 to IF).
{func}`~lazy.datasets.list_datasets` lists every dataset with its size, task
and license without downloading anything:

```python
from lazy import datasets

X, y = datasets.load_dataset("california_housing", return_X_y=True)
datasets.list_datasets()
```

| Name | Rows | Features | Target | Task | What it is | Source | License |
|---|---:|---:|---|---|---|---|---|
| `california_housing` | 20,640 | 8 | `medianHouseValue` | `regression` | Median house values of California census block groups | [OpenML 44977](https://www.openml.org/d/44977) | Public |
| `insurance` | 1,338 | 6 | `charges` | `regression` | Medical insurance charges of US individuals | [OpenML 46931](https://www.openml.org/d/46931) | DbCL v1.0 |
| `diamonds` | 53,940 | 9 | `price` | `regression` | Prices of round-cut diamonds, from ggplot2 | [OpenML 46923](https://www.openml.org/d/46923) | MIT |
| `kings_county` | 21,613 | 21 | `price` | `regression` | House sale prices in King County, WA, 2014-2015 | [OpenML 44989](https://www.openml.org/d/44989) | CC0 |
| `bike_sharing` | 17,379 | 11 | `count` | `regression` | Hourly bike rental counts in Washington, DC | [OpenML 44063](https://www.openml.org/d/44063) | Public |
| `wine_quality` | 6,497 | 12 | `median_wine_quality` | `regression` | Quality scores of red and white Portuguese wines | [OpenML 46964](https://www.openml.org/d/46964) | CC BY 4.0 |
| `ames_housing` | 2,930 | 80 | `Sale_Price` | `regression` | House sale prices in Ames, Iowa, 2006-2010 | [OpenML 43926](https://www.openml.org/d/43926) | Public |
| `concrete` | 1,030 | 8 | `strength` | `regression` | Compressive strength of concrete from its mixture and age | [OpenML 44959](https://www.openml.org/d/44959) | CC BY 4.0 |
| `energy` | 768 | 8 | `heating_load` | `regression` | Heating load of simulated residential buildings | [OpenML 44960](https://www.openml.org/d/44960) | CC BY 4.0 |
| `kin8nm` | 8,192 | 8 | `y` | `regression` | Simulated forward kinematics of an 8-link robot arm | [OpenML 44980](https://www.openml.org/d/44980) | Public |
| `protein` | 45,730 | 9 | `RMSD` | `regression` | Deviation of protein tertiary structures, from CASP 5-9 | [OpenML 44963](https://www.openml.org/d/44963) | CC BY 4.0 |
| `yacht` | 308 | 6 | `Residuary.resistance` | `regression` | Residuary resistance of sailing yacht hulls | [OpenML 42370](https://www.openml.org/d/42370) | CC0 |
| `year` | 515,345 | 90 | `year` | `regression` | Release years of songs from their audio timbre | [OpenML 44027](https://www.openml.org/d/44027) | CC BY 4.0 |
| `dc1` | 434,476 | 12 | `redshift` | `regression` | LSST DESC photo-z Data Challenge 1 galaxy photometry | [Zenodo 10975874](https://zenodo.org/records/10975874) | CC BY 4.0 |
| `plasticc_ddf` | 32,699 | 11 | `true_z` | `regression` | PLAsTiCC simulated LSST light curves of extragalactic objects in the Deep Drilling Fields | [Zenodo 2539456](https://zenodo.org/records/2539456) | CC BY 4.0 |
| `plasticc_ddf_classes` | 32,926 | 11 | `true_target` | `classification` | PLAsTiCC simulated LSST light curves in the Deep Drilling Fields, with their classes | [Zenodo 2539456](https://zenodo.org/records/2539456) | CC BY 4.0 |
| `chirp` | 1,000 | 1 | `y` | `regression` | A noisy chirp with chunks cut out, generated on the spot | Generated | MIT |

Every dataset except DC1, PLAsTiCC and the chirp comes from
[OpenML](https://www.openml.org) and is pinned to its OpenML id, so a later
upload under the same name never changes what is loaded. DC1 is
{func}`~lazy.datasets.fetch_dc1` with both of its files concatenated and the
`"mag-color"` features. The chirp is generated on the spot.

## Train and test splits

DC1 and the chirp come with a train/test split of their own, which
`split=True` returns: DC1's challenge split of 43,486 training and 390,990
test galaxies, and for the chirp, the chunks cut out of the curve. The split
is returned as two {class}`~lazy.datasets.Dataset` objects, or with
`return_X_y=True` as four arrays in the order of
{func}`sklearn.model_selection.train_test_split`. Without `split`, the
training and test rows are concatenated, in that order. The other OpenML
datasets, outside TabArena and OpenML-CTR23, have no split of their own, and
`split=True` raises a `ValueError` for them.

```python
train, test = datasets.load_dataset("dc1", split=True)
X_train, X_test, y_train, y_test = datasets.load_dataset(
    "chirp", split=True, return_X_y=True, random_state=0
)
```

## TabArena

[TabArena](https://arxiv.org/abs/2506.16791) is a living benchmark of tabular
models. Its 51 tasks (13 regression and 38 classification) load by name, as
`"tabarena_<name>"`. Each is an OpenML dataset pinned to its id, together with
the OpenML task that fixes its splits.

Regression tasks:

| Name | Rows | Features | Repeats | OpenML task |
|---|---:|---:|---:|---:|
| `tabarena_airfoil_self_noise` | 1,503 | 5 | 10 | [363612](https://www.openml.org/t/363612) |
| `tabarena_used_fiat_500` | 1,538 | 7 | 10 | [363615](https://www.openml.org/t/363615) |
| `tabarena_concrete_compressive_strength` | 1,030 | 8 | 10 | [363625](https://www.openml.org/t/363625) |
| `tabarena_diamonds` | 53,940 | 9 | 3 | [363631](https://www.openml.org/t/363631) |
| `tabarena_food_delivery_time` | 45,451 | 9 | 3 | [363672](https://www.openml.org/t/363672) |
| `tabarena_healthcare_insurance_expenses` | 1,338 | 6 | 10 | [363675](https://www.openml.org/t/363675) |
| `tabarena_houses` | 20,640 | 8 | 3 | [363678](https://www.openml.org/t/363678) |
| `tabarena_miami_housing` | 13,776 | 15 | 3 | [363686](https://www.openml.org/t/363686) |
| `tabarena_physiochemical_protein` | 45,730 | 9 | 3 | [363693](https://www.openml.org/t/363693) |
| `tabarena_qsar_tid_11` | 5,742 | 1,024 | 3 | [363697](https://www.openml.org/t/363697) |
| `tabarena_qsar_fish_toxicity` | 907 | 6 | 10 | [363698](https://www.openml.org/t/363698) |
| `tabarena_superconductivity` | 21,263 | 81 | 3 | [363705](https://www.openml.org/t/363705) |
| `tabarena_wine_quality` | 6,497 | 12 | 3 | [363708](https://www.openml.org/t/363708) |

Classification tasks:

| Name | Rows | Features | Classes | Repeats | OpenML task |
|---|---:|---:|---:|---:|---:|
| `tabarena_amazon_employee_access` | 32,769 | 9 | 2 | 3 | [363613](https://www.openml.org/t/363613) |
| `tabarena_anneal` | 898 | 38 | 5 | 10 | [363614](https://www.openml.org/t/363614) |
| `tabarena_aps_failure` | 76,000 | 170 | 2 | 3 | [363616](https://www.openml.org/t/363616) |
| `tabarena_bank_marketing` | 45,211 | 13 | 2 | 3 | [363618](https://www.openml.org/t/363618) |
| `tabarena_bank_customer_churn` | 10,000 | 10 | 2 | 3 | [363619](https://www.openml.org/t/363619) |
| `tabarena_bioresponse` | 3,751 | 1,776 | 2 | 3 | [363620](https://www.openml.org/t/363620) |
| `tabarena_blood_transfusion_service_center` | 748 | 4 | 2 | 10 | [363621](https://www.openml.org/t/363621) |
| `tabarena_churn` | 5,000 | 19 | 2 | 3 | [363623](https://www.openml.org/t/363623) |
| `tabarena_coil2000_insurance_policies` | 9,822 | 85 | 2 | 3 | [363624](https://www.openml.org/t/363624) |
| `tabarena_credit_g` | 1,000 | 20 | 2 | 10 | [363626](https://www.openml.org/t/363626) |
| `tabarena_credit_card_clients_default` | 30,000 | 23 | 2 | 3 | [363627](https://www.openml.org/t/363627) |
| `tabarena_customer_satisfaction_in_airline` | 129,880 | 21 | 2 | 3 | [363628](https://www.openml.org/t/363628) |
| `tabarena_diabetes` | 768 | 8 | 2 | 10 | [363629](https://www.openml.org/t/363629) |
| `tabarena_diabetes130us` | 71,518 | 47 | 2 | 3 | [363630](https://www.openml.org/t/363630) |
| `tabarena_ecommerce_shipping_data` | 10,999 | 10 | 2 | 3 | [363632](https://www.openml.org/t/363632) |
| `tabarena_fitness_club` | 1,500 | 6 | 2 | 10 | [363671](https://www.openml.org/t/363671) |
| `tabarena_give_me_some_credit` | 150,000 | 10 | 2 | 3 | [363673](https://www.openml.org/t/363673) |
| `tabarena_hazelnut_spread_contaminant_detection` | 2,400 | 30 | 2 | 10 | [363674](https://www.openml.org/t/363674) |
| `tabarena_heloc` | 10,459 | 23 | 2 | 3 | [363676](https://www.openml.org/t/363676) |
| `tabarena_hiva_agnostic` | 3,845 | 1,617 | 3 | 3 | [363677](https://www.openml.org/t/363677) |
| `tabarena_hr_analytics_job_change_of_data_scientists` | 19,158 | 12 | 2 | 3 | [363679](https://www.openml.org/t/363679) |
| `tabarena_in_vehicle_coupon_recommendation` | 12,684 | 24 | 2 | 3 | [363681](https://www.openml.org/t/363681) |
| `tabarena_is_this_a_good_customer` | 1,723 | 13 | 2 | 10 | [363682](https://www.openml.org/t/363682) |
| `tabarena_kddcup09_appetency` | 50,000 | 212 | 2 | 3 | [363683](https://www.openml.org/t/363683) |
| `tabarena_marketing_campaign` | 2,240 | 25 | 2 | 10 | [363684](https://www.openml.org/t/363684) |
| `tabarena_maternal_health_risk` | 1,014 | 6 | 3 | 10 | [363685](https://www.openml.org/t/363685) |
| `tabarena_naticusdroid` | 7,491 | 86 | 2 | 3 | [363689](https://www.openml.org/t/363689) |
| `tabarena_online_shoppers_intention` | 12,330 | 17 | 2 | 3 | [363691](https://www.openml.org/t/363691) |
| `tabarena_polish_companies_bankruptcy` | 5,910 | 64 | 2 | 3 | [363694](https://www.openml.org/t/363694) |
| `tabarena_qsar_biodeg` | 1,054 | 41 | 2 | 10 | [363696](https://www.openml.org/t/363696) |
| `tabarena_sdss17` | 78,053 | 11 | 3 | 3 | [363699](https://www.openml.org/t/363699) |
| `tabarena_seismic_bumps` | 2,584 | 15 | 2 | 3 | [363700](https://www.openml.org/t/363700) |
| `tabarena_splice` | 3,190 | 60 | 3 | 3 | [363702](https://www.openml.org/t/363702) |
| `tabarena_students_dropout_and_academic_success` | 4,424 | 36 | 3 | 3 | [363704](https://www.openml.org/t/363704) |
| `tabarena_taiwanese_bankruptcy_prediction` | 6,819 | 94 | 2 | 3 | [363706](https://www.openml.org/t/363706) |
| `tabarena_website_phishing` | 1,353 | 9 | 3 | 10 | [363707](https://www.openml.org/t/363707) |
| `tabarena_mic` | 1,699 | 111 | 8 | 10 | [363711](https://www.openml.org/t/363711) |
| `tabarena_jm1` | 10,885 | 21 | 2 | 3 | [363712](https://www.openml.org/t/363712) |

`split=True` gives TabArena's split `fold`, default 0: fold `fold % 3` of
repeat `fold // 3` of the task's three-fold splits. TabArena uses 10 repeats
of a task under 2,500 rows and 3 otherwise, so `fold` runs from 0 to 29, or
from 0 to 8. The task's split file, 0.3 to 72 MB, is downloaded once,
checked against its checksum and cached under
{func}`~lazy.datasets.data_home`. The rows keep their labels in the whole
table. TabArena scores regression by the RMSE on each split; classification
splits keep the class labels.

```python
train, test = datasets.load_dataset("tabarena_houses", split=True, fold=4)
model = lazy.LazyModel().fit(train.X, train.y)
model.score(test.X, test.y)
```

The datasets load as OpenML gives them, so the grades of
`tabarena_diamonds` are not ordered as those of `diamonds` are. Each dataset
keeps the license that TabArena states for it, which the `license` column
gives. If you use them, cite TabArena: Erickson et al. 2025, *TabArena: A
Living Benchmark for Machine Learning on Tabular Data*, NeurIPS,
arXiv:2506.16791.

## OpenML-CTR23

OpenML-CTR23 is a curated suite of regression tasks, [OpenML study
353](https://www.openml.org/s/353), chosen by fixed criteria: 500 to 100,000
rows, rows drawn independently, and a target that a linear model does not
fit exactly. Its 35 tasks load by name, as `"ctr23_<name>"`, each pinned as
TabArena's are:

| Name | Rows | Features | Repeats | License | OpenML task |
|---|---:|---:|---:|---|---:|
| `ctr23_abalone` | 4,177 | 8 | 1 | CC BY 4.0 | [361234](https://www.openml.org/t/361234) |
| `ctr23_airfoil_self_noise` | 1,503 | 5 | 1 | CC BY 4.0 | [361235](https://www.openml.org/t/361235) |
| `ctr23_auction_verification` | 2,043 | 7 | 1 | CC BY 4.0 | [361236](https://www.openml.org/t/361236) |
| `ctr23_brazilian_houses` | 10,692 | 9 | 1 | CC0 | [361267](https://www.openml.org/t/361267) |
| `ctr23_california_housing` | 20,640 | 8 | 1 | Public | [361255](https://www.openml.org/t/361255) |
| `ctr23_cars` | 804 | 17 | 10 | Public | [361622](https://www.openml.org/t/361622) |
| `ctr23_concrete_compressive_strength` | 1,030 | 8 | 1 | CC BY 4.0 | [361237](https://www.openml.org/t/361237) |
| `ctr23_cps88wages` | 28,155 | 6 | 1 | Public | [361261](https://www.openml.org/t/361261) |
| `ctr23_cpu_activity` | 8,192 | 21 | 1 | Public | [361256](https://www.openml.org/t/361256) |
| `ctr23_diamonds` | 53,940 | 9 | 1 | Public | [361257](https://www.openml.org/t/361257) |
| `ctr23_energy_efficiency` | 768 | 8 | 10 | CC BY 4.0 | [361617](https://www.openml.org/t/361617) |
| `ctr23_fifa` | 19,178 | 28 | 1 | CC0 | [361272](https://www.openml.org/t/361272) |
| `ctr23_forest_fires` | 517 | 12 | 10 | CC BY 4.0 | [361618](https://www.openml.org/t/361618) |
| `ctr23_fps_benchmark` | 24,624 | 43 | 1 | CC BY | [361268](https://www.openml.org/t/361268) |
| `ctr23_geographical_origin_of_music` | 1,059 | 116 | 1 | CC BY 4.0 | [361243](https://www.openml.org/t/361243) |
| `ctr23_grid_stability` | 10,000 | 12 | 1 | CC BY 4.0 | [361251](https://www.openml.org/t/361251) |
| `ctr23_health_insurance` | 22,272 | 11 | 1 | GPL (>= 2) | [361269](https://www.openml.org/t/361269) |
| `ctr23_kin8nm` | 8,192 | 8 | 1 | Public | [361258](https://www.openml.org/t/361258) |
| `ctr23_kings_county` | 21,613 | 21 | 1 | CC0 | [361266](https://www.openml.org/t/361266) |
| `ctr23_miami_housing` | 13,932 | 15 | 1 | CC0 | [361260](https://www.openml.org/t/361260) |
| `ctr23_moneyball` | 1,232 | 14 | 1 | Public | [361616](https://www.openml.org/t/361616) |
| `ctr23_naval_propulsion_plant` | 11,934 | 14 | 1 | CC BY 4.0 | [361247](https://www.openml.org/t/361247) |
| `ctr23_physiochemical_protein` | 45,730 | 9 | 1 | CC BY 4.0 | [361241](https://www.openml.org/t/361241) |
| `ctr23_pumadyn32nh` | 8,192 | 32 | 1 | Public | [361259](https://www.openml.org/t/361259) |
| `ctr23_qsar_fish_toxicity` | 908 | 6 | 10 | CC BY 4.0 | [361621](https://www.openml.org/t/361621) |
| `ctr23_red_wine` | 1,599 | 11 | 1 | CC BY 4.0 | [361250](https://www.openml.org/t/361250) |
| `ctr23_sarcos` | 48,933 | 21 | 1 | Public | [361254](https://www.openml.org/t/361254) |
| `ctr23_socmob` | 1,156 | 5 | 1 | Non-commercial scholarly and teaching purposes. | [361264](https://www.openml.org/t/361264) |
| `ctr23_solar_flare` | 1,066 | 10 | 1 | CC BY 4.0 | [361244](https://www.openml.org/t/361244) |
| `ctr23_space_ga` | 3,107 | 6 | 1 | Public | [361623](https://www.openml.org/t/361623) |
| `ctr23_student_performance_por` | 649 | 30 | 10 | CC BY 4.0 | [361619](https://www.openml.org/t/361619) |
| `ctr23_superconductivity` | 21,263 | 81 | 1 | CC BY 4.0 | [361242](https://www.openml.org/t/361242) |
| `ctr23_video_transcoding` | 68,784 | 18 | 1 | CC BY 4.0 | [361252](https://www.openml.org/t/361252) |
| `ctr23_wave_energy` | 72,000 | 48 | 1 | CC BY 4.0 | [361253](https://www.openml.org/t/361253) |
| `ctr23_white_wine` | 4,898 | 11 | 1 | CC BY 4.0 | [361249](https://www.openml.org/t/361249) |

`split=True` gives the task's split `fold`, default 0: fold `fold % 10` of
repeat `fold // 10` of its ten-fold splits. A task under 1,000 rows repeats
them 10 times, so `fold` runs from 0 to 99; the others have one repeat, and
`fold` runs from 0 to 9. The split files are 0.1 to 11 MB.

```python
train, test = datasets.load_dataset("ctr23_kin8nm", split=True, fold=3)
```

Six of these datasets also load under their plain names, from the same OpenML
data, without a split: `california_housing`, `concrete`, `energy`,
`kin8nm`, `kings_county` and `protein`. The month and day of
`ctr23_forest_fires`, which OpenML stores as text, load as ordered
categories. If you use
the suite, cite Fischer et al. 2023, *OpenML-CTR23: A curated tabular
regression benchmarking suite*, AutoML Conference, workshop track.

## MulTaBench

[MulTaBench](https://arxiv.org/abs/2605.10616) is a benchmark of tables with
columns of text or images. Its 80 datasets (40 regression and 40
classification) load by name, as
`"multabench_<name>"`, from the
[Hugging Face Hub](https://huggingface.co/multabench), each pinned to the commit
that the `multabench` package 0.2.1 pins. They need the `multabench` extra,
which reads their parquet tables:

```console
pip install 'lazy-tfm[multabench]'
```

In each task type, 20 datasets have columns of text, and 20 have a column of
images, often with text too (40 text and 40 image datasets in total).
`list_datasets()` lists them with the others: MulTaBench's tier
(`core` or `extended`) and kind are in the description. The image column holds
the paths of the extracted image files, which {mod}`lazy.image` reads, and
{attr}`Dataset.modalities <lazy.datasets.Dataset.modalities>` names each
column of text or images, as MulTaBench types them. That map goes straight
to {class}`lazy.Tabularizer`:

```python
train, test = datasets.load_dataset("multabench_khaadi_clothes", split=True)
model = lazy.make_pipeline(lazy.Tabularizer(train.modalities), lazy.LazyModel())
model.fit(train.X, train.y)
model.score(test.X, test.y)
```

`split=True` gives MulTaBench's own split, TabArena's: three folds repeated
twice with seed 42, chosen by `fold` (0 to 5, default 0), stratified on the
target for classification when class counts allow. By default,
`size="10k"` keeps at most 10,000 training and 5,000 test rows of each split,
as MulTaBench's results do; `size="full"` keeps them all. The rows keep their
labels in the whole table.

The 40 regression tables total 210 MB, and their images take from 10 MB to
9.3 GB (24 GB for all 20); the 40 classification tables total 197 MB
(excluding image downloads). Images download with the table and are extracted
once under
{func}`~lazy.datasets.data_home`; `images=False` skips them, and the image
column then holds the files' names and is left out of `modalities`. Each dataset keeps the licence of its
source, which the `license` column links. If you use them, cite MulTaBench:
Arazi et al. 2026, *MulTaBench: Benchmarking Multimodal Tabular Learning with
Text and Image*, NeurIPS, arXiv:2605.10616.

## PLAsTiCC

The Photometric LSST Astronomical Time-Series Classification Challenge
(PLAsTiCC) simulated three years of LSST light curves of transient and
variable objects. `"plasticc_ddf"` is its test objects in the Deep Drilling
Fields (DDF), the fields that LSST revisits most often, from the unblinded
data on [Zenodo 2539456](https://zenodo.org/records/2539456). The first file
of test light curves holds exactly the 32,926 DDF objects. The 227 galactic
objects have no redshift, so the dataset keeps the 32,699 extragalactic ones,
from z = 0.04 to 3.35.

The target is the true redshift, `true_z`. Each row has 11 features:

| Column | What it holds |
|---|---|
| `hostgal_photoz`, `hostgal_photoz_err` | The photometric redshift of the host galaxy, and its error |
| `mwebv` | The Milky Way's reddening E(B-V) towards the object |
| `ra`, `decl` | The position, in degrees |
| `flux_u` to `flux_y` | One column per LSST band (`ugrizy`); each cell is a 1-D float64 array of the band's fluxes in order of time |

The six flux columns are time series. A median object has 56 points in each
band and 70 in `u`. {attr}`Dataset.modalities <lazy.datasets.Dataset.modalities>`
maps them to `"time"`, so {class}`lazy.Tabularizer` encodes them with
{mod}`lazy.time` encoders:

```python
dataset = datasets.load_dataset("plasticc_ddf")
model = lazy.make_pipeline(
    lazy.Tabularizer(dataset.modalities), lazy.LazyModel()
)
```

The loader drops every column that gives away the answer or is not an
observation: the other `true_*` columns, the spectroscopic redshift
`hostgal_specz`, the distance modulus `distmod`, the class `true_target`, the
true fluxes `tflux_*`, `ddf_bool`, `target`, `libid_cadence` and `object_id`.
The times of the fluxes, their errors and their detection flags are left out
too. The dataset has no train/test split of its own.

`"plasticc_ddf_classes"` is the same file's objects for classification: all
32,926, the galactic ones too, with the same 11 features, and the target
`true_target`, the code of the model each object was simulated from, as an
unordered {class}`pandas.Categorical` of strings, so that a model reads it as
classes (see {doc}`classification`). The
file holds 18 classes, from 15,986 objects of class `"42"` to 2 of class
`"64"`; Kessler et al. 2019 name the model of each code. With more than ten
classes, it needs a model that takes as many, such as TabPFN v3 or v3.5, or
TabICL's hierarchy. A rare class may fall in a test fold and not in its
training rows; {func}`~lazy.metrics.summarize_classes` scores such a label
with `unseen="floor"`. It reads the table of `raw=True` (below), parsing it
on first use.

The two files total 306 MB. The first load downloads them and parses them,
which takes about 10 seconds; it caches the parsed table, 89 MB, beside them,
and later loads read it in under a second. The data are licensed CC BY 4.0. If
you use them, cite the PLAsTiCC team et al. 2018, *The Photometric LSST
Astronomical Time-series Classification Challenge (PLAsTiCC): Data set*,
arXiv:1810.00001, and Kessler et al. 2019, *Models and Simulations for the
Photometric LSST Astronomical Time Series Classification Challenge
(PLAsTiCC)*, PASP 131, 094501. Hložek et al. 2023, ApJS 267, 25, report the
challenge's results.

### The raw light curves

`load_dataset("plasticc_ddf", raw=True)` returns everything the two files
hold, for all 32,926 DDF objects, the 227 galactic ones included. It is the
data to build a task from, such as a classification by `true_target` or a
resampling of each band onto an even grid; it is not a table that a model
reads as it is. One row is one object, in order of `object_id`. The target is
still `true_z`, which is `NaN` for a galactic object, whose simulated redshift
is 0 in the file. `modalities` maps the six `flux_<band>` columns to `"time"`,
as in the default table.

The columns of numbers are every column of the metadata but `true_z`, in the
file's order; the columns marked as truth are the simulation's, which a
benchmark must not read as features:

| Column | Type | What it holds |
|---|---|---|
| `object_id` | int64 | The object's id in PLAsTiCC |
| `ra`, `decl` | float64 | The position, in degrees |
| `ddf_bool` | int64 | 1: the object is in a Deep Drilling Field |
| `hostgal_specz` | float64 | The host galaxy's spectroscopic redshift; -9 where there is none |
| `hostgal_photoz`, `hostgal_photoz_err` | float64 | The host galaxy's photometric redshift and its error; 0 for a galactic object |
| `distmod` | float64 | The distance modulus from `hostgal_photoz`; -9 for a galactic object |
| `mwebv` | float64 | The Milky Way's reddening E(B-V) towards the object |
| `target` | int64 | The class as the challenge blinded it: 0 for every object |
| `true_target` | int64 | Truth: the class, a code of Kessler et al. 2019, Table 1 |
| `true_submodel` | int64 | Truth: the model of the class that simulated the object |
| `true_distmod`, `true_lensdmu`, `true_vpec`, `true_rv`, `true_av` | float64 | Truth: the distance modulus, its lensing shift, the peculiar velocity in km/s, and the host's dust R_V and A_V |
| `true_peakmjd` | float64 | Truth: the time of the peak, as an MJD |
| `libid_cadence` | int64 | The simulation's cadence library entry |
| `tflux_u` to `tflux_y` | float64 | Truth: a true flux in each band; 0 but for the galactic classes and AGN (88) |

Four columns per band of `ugrizy` follow, 24 in all, each cell a 1-D array
of the band's points in order of time. They are grouped by field, then by band:
`mjd_u` to `mjd_y`, then `flux_u` to `flux_y`, `flux_err_u` to `flux_err_y`
and `detected_bool_u` to `detected_bool_y`.

| Column | Type | What it holds |
|---|---|---|
| `mjd_<band>` | float64 | The time of each observation, as an MJD (days) |
| `flux_<band>` | float64 | The flux, in the FLUXCAL units of PLAsTiCC; as in the default table |
| `flux_err_<band>` | float64 | The flux's error, in the same units |
| `detected_bool_<band>` | bool | PLAsTiCC's flag of a detection in the difference image |

The extragalactic rows hold the default table's features, fluxes and
targets exactly. The first raw load parses both files, which takes about 13
seconds, and caches the parsed table, 280 MB, beside them; later loads read it
in about a second.

## The chirp

The chirp is a toy problem with one feature, `x`, and the target
y = A(x) sin(φ(x)) on 0 ≤ x ≤ 10, where the amplitude A(x) = 1 + 0.2x grows
from 1 to 3 and the frequency φ′(x)/2π = 0.2 + 0.03x from 0.2 to 0.5 cycles
per unit of x. Gaussian noise is added to the training rows, and chunks of x
are cut out as the test rows without noise, so the true curve is known where
a model has to interpolate. It is the only dataset that takes options, passed
to {func}`~lazy.datasets.load_dataset` as keywords:

| Option | Default | What it sets |
|---|---|---|
| `n_samples` | 1000 | Points evenly spaced over 0 ≤ x ≤ 10, before the gaps are cut |
| `noise` | 0.2 | The standard deviation of the noise on the training targets |
| `n_gaps` | 3 | How many chunks to cut out; 0 for none |
| `gap_width` | 0.04 | Each chunk's width, as a fraction of the range of x |
| `random_state` | `None` | A seed or a NumPy Generator, for the noise and where the gaps fall |

The gaps never overlap: the range is cut into `n_gaps` equal segments, and
each segment holds one gap, placed at random.

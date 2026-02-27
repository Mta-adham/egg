# CHANGELOG

<!-- version list -->

## v4.0.0 (2026-02-24)

### Bug Fixes

- Added missing argument in lit_spectral_cnn
  ([`cf18b20`](https://github.com/omegga-software/eggseer/commit/cf18b20ba79b1708b7889c268df2ea3b03c68eaf))

- Corrected KPI calculation to use 0.9 hatch rate discount. Separated plotting and computation in
  KPI analyzer.
  ([`6496c4c`](https://github.com/omegga-software/eggseer/commit/6496c4caf2c115620d4d3d51487b979a1cb36613))

- Corrected KPI calculation to use 0.9 hatch rate discount. Separated plotting and computation in
  KPI analyzer.
  ([`8c983ab`](https://github.com/omegga-software/eggseer/commit/8c983ab8cbd43299bc99174d062c892e52797939))

- Ensure item() is not called on scaler
  ([`1587905`](https://github.com/omegga-software/eggseer/commit/15879058b903d1de83b85e56d504837b49bfdcc2))

- Fixed time-series config for b51 (label_exist=True), batch number for b86. Corrected config
  inheritance order (common_params first, then default)
  ([`4bde2d3`](https://github.com/omegga-software/eggseer/commit/4bde2d3cacdff5adbaa550efbb89339089eb9f9d))

- Fixed time-series config for b51 (label_exist=True), batch number for b86. Corrected config
  inheritance order (common_params first, then default)
  ([`7e34235`](https://github.com/omegga-software/eggseer/commit/7e3423538a931ecca5d77b082a61b0213436c616))

- Incorrect import
  ([`e861e25`](https://github.com/omegga-software/eggseer/commit/e861e25462db41af1396b6c7463485656b4dbe3f))

- Made path_type="wandb" explicit in lit_transie checkpoint loader
  ([`5252d18`](https://github.com/omegga-software/eggseer/commit/5252d18ce1665080a8aee3ac5c75b637ae296e39))

- Manual egg exclusion in prediction pipeline. minor fixes.
  ([`de51609`](https://github.com/omegga-software/eggseer/commit/de51609b2b566719b018ecabc3236f31a16766dc))

- Missing type annotation
  ([`aa29e84`](https://github.com/omegga-software/eggseer/commit/aa29e8436cc6ab313d58c5d731d9a09dce9d3ab6))

- Trainer arguments passing. Load parquet with fastparquet, which is allowed for ec2 instance
  ([`f802b43`](https://github.com/omegga-software/eggseer/commit/f802b43fada6147e04e7672b871b099d8b8c7eb9))

- Typo in integration_time_ms batch b33
  ([`31ceab1`](https://github.com/omegga-software/eggseer/commit/31ceab18287b71ced79d4232d8b6b36a37cb4135))

- Typo in integration_time_ms batch b34
  ([`413f73e`](https://github.com/omegga-software/eggseer/commit/413f73e1afc8dc2c19e0bb461022661db618f038))

- Wrong assignment of "sex" to "sex_annotation" in core/time_series/processing/rnn_main.py
  ([`38f277e`](https://github.com/omegga-software/eggseer/commit/38f277e6d1a0b1364f185c1793af67d91268539c))

- Wrong returned variable of the function clamp_t_padded
  ([`38489dd`](https://github.com/omegga-software/eggseer/commit/38489ddd6e4f078ec1052918dac6d534b545aadf))

- Wrong returned variable of the function clamp_t_padded
  ([`17e5cab`](https://github.com/omegga-software/eggseer/commit/17e5cab4478f1f5f3c464119d238a51d1075332b))

- **dashboard**: Fixed import bug
  ([`ef6ed9c`](https://github.com/omegga-software/eggseer/commit/ef6ed9c8b99bef09963402ecaa9c1bd03bbb27a7))

- **dashboard**: Fixed import bug
  ([`7fb2c79`](https://github.com/omegga-software/eggseer/commit/7fb2c79da43bcd41ccc4b0d12fb71ced2dfc4f82))

- **dashboard**: Fixed thresholded_csv not found bug in Thresholder
  ([`d1b9970`](https://github.com/omegga-software/eggseer/commit/d1b9970e81130547bcde4358348aed8e87e5ecdc))

- **prediction**: Fixed auto_t_end overrides. Added pushing unadj probabilities to prediction
  results
  ([`0306a23`](https://github.com/omegga-software/eggseer/commit/0306a237d6316b3409d4b846914b30334350eb3b))

- **predictor**: Fixed faulty config initialization
  ([`5d38aac`](https://github.com/omegga-software/eggseer/commit/5d38aac81006313de1ab1701f706dc578073f2ec))

- **predictor**: Fixed faulty domain label creation
  ([`aa0817f`](https://github.com/omegga-software/eggseer/commit/aa0817f55bfc3177cf3ce13382c07751b6d8a298))

- **time-series**: Fixed the egg counting bug that excluded is_no_measurement eggs
  ([`cdde6b9`](https://github.com/omegga-software/eggseer/commit/cdde6b916c1d26fba64abd590c802bb78628005f))

- **time-series**: Remove a duplicate line
  ([`4c49e1a`](https://github.com/omegga-software/eggseer/commit/4c49e1acace80c1f51350f8f08c64bfae6ba9d09))

### Chores

- Add arguments for reprocess time series entry script
  ([`c279866`](https://github.com/omegga-software/eggseer/commit/c279866f04839440c675e3b03d187f6e77acc0f6))

- Added 12ms for b73 - 76 avgteflon
  ([`31dda11`](https://github.com/omegga-software/eggseer/commit/31dda11316a8ca7f1e5ac9e2b20e097ae9fc1b0d))

- Added 12ms time-series configs for avgteflon variant
  ([`f4687a2`](https://github.com/omegga-software/eggseer/commit/f4687a2b85e2dbea24fc7f1a593bb2bbd1970f76))

- Added 72 labels. Minor fixes
  ([`7f2f1c2`](https://github.com/omegga-software/eggseer/commit/7f2f1c28d60a2f58941477c485b80c2caf49c7f1))

- Added additional DL trainer condition
  ([`bdd1686`](https://github.com/omegga-software/eggseer/commit/bdd168655f25741f6ef07b951c1feec815df9e4b))

- Added avgteflon time-series configs
  ([`e3fd994`](https://github.com/omegga-software/eggseer/commit/e3fd9940bb52268b72f55812ee4acb5dc13c955a))

- Added b66 and b67 avgteflon ts configs. Changed B67 and 68 label_exist to True. Added b67 and b68
  label extraction.
  ([`ccbde65`](https://github.com/omegga-software/eggseer/commit/ccbde653ac8b0bb1073e63beb454a56525a1dd9d))

- Added b71 and 72 ts configs
  ([`ed1e7a2`](https://github.com/omegga-software/eggseer/commit/ed1e7a2cf385ca7f297bf01994a368199c800ab1))

- Added b85 b86 inference configs. Bugs fixed
  ([`99bb2c0`](https://github.com/omegga-software/eggseer/commit/99bb2c020bdea3e80e76f467d8c31a136845babc))

- Added b85 b86 inference configs. Bugs fixed
  ([`70d0ce9`](https://github.com/omegga-software/eggseer/commit/70d0ce9d37c30a019b024d58928991edc929a4aa))

- Added b87 b88 time-series config
  ([`3c89eeb`](https://github.com/omegga-software/eggseer/commit/3c89eebf8935c416d3085cbc9dbbcf30f5f622b2))

- Added b87 b88 time-series config
  ([`3fdd43b`](https://github.com/omegga-software/eggseer/commit/3fdd43b294cf2e0ce24658ac47732de4276d3264))

- Added batch 75 76 time-series config. Updated config script for WandB logging. Updated trainer
  configs.
  ([`a21600e`](https://github.com/omegga-software/eggseer/commit/a21600ec85869037540f7af1cb526924684b53ab))

- Added configs for b90_long. set label_exist=True for b90
  ([`0442f07`](https://github.com/omegga-software/eggseer/commit/0442f0794151580c5f314b10191b4d97e54b7b6d))

- Added dockerfile for eggseer-gpu container
  ([`836c38c`](https://github.com/omegga-software/eggseer/commit/836c38ca643db3aa57b165bb3ee745f2bf9dba35))

- Added LOBO iterator and dict-to-yaml-s3-writer. Fixed KPI plotting problem when no constraint is
  satisfied.
  ([`536662d`](https://github.com/omegga-software/eggseer/commit/536662db507c84864ea96a245b5128540a35d37b))

- Added miscellaneous small functionalities
  ([`35ab8c7`](https://github.com/omegga-software/eggseer/commit/35ab8c7a2effdd932a3761bf2fdec132da8edc7a))

- Added prediction and ts config
  ([`c3dd479`](https://github.com/omegga-software/eggseer/commit/c3dd479af81df9b0f1b4878d21b956da05dc3d15))

- Added reusable script for quickly evaluating accuracy
  ([`714eb3c`](https://github.com/omegga-software/eggseer/commit/714eb3c93d625f6fd5149b1fbb221f74d2206847))

- Added select_trolleys to the schema
  ([`dc00846`](https://github.com/omegga-software/eggseer/commit/dc00846cfee7f29e17dc23817a7df0ffc89e6e2e))

- Added tpye annotations. Added batch 70 label extraction constants. Added debug level argument for
  reprocess. Edited dependency to keep streamlit up-to-date. Added zip and unzip to Dockerfile.
  ([`d6a61ea`](https://github.com/omegga-software/eggseer/commit/d6a61ea9e103f490dbd87ac33dade8882ee0d2c0))

- Adjust base Dockerfile, requirements, and dev-container config
  ([`e8106f4`](https://github.com/omegga-software/eggseer/commit/e8106f45197d772b6c5bb3170e78337d32f4f6b1))

- Avgteflon reprocessing for b66 b67
  ([`3a29376`](https://github.com/omegga-software/eggseer/commit/3a2937607a14f0e95777aea9e4e036f001a599f9))

- Change logger name from "eggseer" to __name__
  ([`c52cdc0`](https://github.com/omegga-software/eggseer/commit/c52cdc043e8897d32c4613a803b161ab46ed93ca))

- Correct .gitignore (remove prod.yaml) and pip dependency, removed CMD in Dockerfile
  ([`99675dc`](https://github.com/omegga-software/eggseer/commit/99675dc29d85b930afecbf4f7b95065d2fb9c3b2))

- Evaluation scripts for VALO batch 66 and 67
  ([`b7ecbb1`](https://github.com/omegga-software/eggseer/commit/b7ecbb1fd30e79b6730939af1bf3e2cf201e697a))

- Formatting and small fixes
  ([`6e9b93c`](https://github.com/omegga-software/eggseer/commit/6e9b93cb09ec35f406c0b819099a3bf1d10e3fcb))

- Ignore files for git and pyright
  ([`6c1d35d`](https://github.com/omegga-software/eggseer/commit/6c1d35d4c0ecb18cea04e5a6759c5d4a35fa8436))

- Make distribution plot of data_check compatible to our pipeline
  ([`7847810`](https://github.com/omegga-software/eggseer/commit/7847810fbefe10d3f51275d7235cf052faaeaa86))

- Making prior adjuster less verbose
  ([`7d16005`](https://github.com/omegga-software/eggseer/commit/7d1600557c71b0e1ffcba00a8a60b0a7aa8253b6))

- Miscellaneous formatting
  ([`01520a2`](https://github.com/omegga-software/eggseer/commit/01520a2dcd29d2320688d15d34ec2f135a3dd4dd))

- Reduce the verbosity of time-series dataset finder.
  ([`7556633`](https://github.com/omegga-software/eggseer/commit/7556633b63f00fe48a791343030d659c85c4304e))

- Refactor deep learning library
  ([`4b573e1`](https://github.com/omegga-software/eggseer/commit/4b573e100c0f14f4a887c968822befd22d874178))

- Relocate Dockerfile of eggseer-dashboard
  ([`3bdcedb`](https://github.com/omegga-software/eggseer/commit/3bdcedb0b441ce71b7123895d4051f051a01e658))

- Remove unnecessary files and minox fix
  ([`a982991`](https://github.com/omegga-software/eggseer/commit/a98299199d6e8930df701ae63aab797c87665037))

- Removed legacy time-series configs
  ([`fe4ff91`](https://github.com/omegga-software/eggseer/commit/fe4ff9180d1f3a022473ffcb97200bbfd068b925))

- Removed obsolete batch fix
  ([`b72080b`](https://github.com/omegga-software/eggseer/commit/b72080b3c7455aa28f1f312e8813bf2702bc76c4))

- Removed obsolete fit_predict_eval function
  ([`595833a`](https://github.com/omegga-software/eggseer/commit/595833a0a1d1af2894480a83eefe3bb914b8fd45))

- Removed obsolete fit_predict_eval function
  ([`56b74e8`](https://github.com/omegga-software/eggseer/commit/56b74e8d76f750a1c006b823177e2de3935df5e0))

- Removed obsolete helper scripts
  ([`7378968`](https://github.com/omegga-software/eggseer/commit/737896867ba215902a5b99d15a1948d5ae9aaddc))

- Removed unnecessary lines
  ([`9478e50`](https://github.com/omegga-software/eggseer/commit/9478e506e9e28bbda23666aac1b7d4fd9d18b023))

- Removed unnecessary script
  ([`f613a3f`](https://github.com/omegga-software/eggseer/commit/f613a3f504407049f14b94189f0297a809171ad7))

- Removed unused .py files
  ([`87afcc4`](https://github.com/omegga-software/eggseer/commit/87afcc4573e81f8c040f33fa008b50745cf01792))

- Removed unused and obsolete run scripts
  ([`e7f31e6`](https://github.com/omegga-software/eggseer/commit/e7f31e6420d7bb9ed9a660cbe54b288cfd18c62e))

- Removed unused and obsolete run scripts
  ([`b1c137f`](https://github.com/omegga-software/eggseer/commit/b1c137f88d8ad0e4597ceb747e50c2b11a27586a))

- Removed unused files (constants), modules (evaluation partially), and tasks
  ([`1cbc817`](https://github.com/omegga-software/eggseer/commit/1cbc817ef95455e5539e399ef9a7c3a860b79dd8))

- Removed unused files (constants), modules (evaluation partially), and tasks
  ([`735961b`](https://github.com/omegga-software/eggseer/commit/735961b50d169cf190e5ce77e65c0eabf36122f5))

- Removed unused libraries (evluation scripts, old prediction, old time-series processing)
  ([`e779a96`](https://github.com/omegga-software/eggseer/commit/e779a9619c8bb04c6ea9978523eb3d17fd151e5c))

- Removed unused libraries (evluation scripts, old prediction, old time-series processing)
  ([`075963c`](https://github.com/omegga-software/eggseer/commit/075963c8e6127643f843a376915e6a4a59387c6b))

- Second stage of prediction for b49
  ([`efc65f9`](https://github.com/omegga-software/eggseer/commit/efc65f9167180468105e4ab4ca01b7473237937f))

- Separate prod and dev-user repo. Remove attachment of environment variables to the submitted
  tasks. These will be managed by AWS secrets.
  ([`4837c24`](https://github.com/omegga-software/eggseer/commit/4837c241dc08dd19c73fe4d5f4d34db0a1218b05))

- Simplified logger
  ([`69f6a38`](https://github.com/omegga-software/eggseer/commit/69f6a3807b370c93fbd6536c66bcca97c1a50c96))

- Syntax, formating, minor fixes, logging
  ([`4549988`](https://github.com/omegga-software/eggseer/commit/454998853fa1357773732aa374ff142fb070eff5))

- Update configs for b64-b66 predictions
  ([`edbd313`](https://github.com/omegga-software/eggseer/commit/edbd313c5fa11720800d45db296e6998f94f4759))

- Update default time-series configs for b31-33, 41
  ([`ff86bf0`](https://github.com/omegga-software/eggseer/commit/ff86bf0c4dabcaaef9c491d0147fef31c62603df))

- Update gitignore, project.tomal, prune unused file, added streamlit to Dockerfile, shortened
  logging, removed unfert filtering in embedding creation
  ([`b4d3c4d`](https://github.com/omegga-software/eggseer/commit/b4d3c4d3efc499206801e96c5b841df548933c90))

- Updated configs for b72, 73 and 75 for labels
  ([`307e637`](https://github.com/omegga-software/eggseer/commit/307e637cc3771b05fe69c3ab30fc3ebe46752bd3))

- Updated reprocess-time-series script for b72, b73, b75
  ([`8313597`](https://github.com/omegga-software/eggseer/commit/831359783e640309034e17ef4db4c61e22d1cc3b))

- Upgrade docker package dependencies
  ([`4689d70`](https://github.com/omegga-software/eggseer/commit/4689d705d61b52c4c3f013f5e5ee1ff5aa43520f))

- **aws**: Changed eggseer-thresholder to eggseer-dashboard
  ([`c8e1546`](https://github.com/omegga-software/eggseer/commit/c8e15464bb401fc76564b46f88b148ecb1f86765))

- **config**: Update configs for b31-b33, b43, b47-b50, b54
  ([`f476dc8`](https://github.com/omegga-software/eggseer/commit/f476dc8214fa29cc29cb6c5d640cf15cff3594c0))

- **config**: Updated trainer configs. Remove unused or situational trainer configs
  ([`1cc1f9c`](https://github.com/omegga-software/eggseer/commit/1cc1f9c530ecac94ca2eb17276df765a48b5bbd5))

- **configs**: Batch-configs and run task configs
  ([`05fbc32`](https://github.com/omegga-software/eggseer/commit/05fbc32059ce92276ed79abb398a2bc84f597e27))

- **configs**: Change local task name from 'local' to 'task'
  ([`1255c03`](https://github.com/omegga-software/eggseer/commit/1255c0358e165d3dd445741b5ac083a9a2f953df))

- **configs**: Removed redundant time-series config parameters
  ([`845133c`](https://github.com/omegga-software/eggseer/commit/845133c528e798aa209a6e98e96410dbc2b25929))

- **configs**: Update task configs
  ([`ea8a8e9`](https://github.com/omegga-software/eggseer/commit/ea8a8e96ec9055c234cff5d5b7066ff62f5ec219))

- **dev-container**: Added rainbow-csv VScode extension
  ([`54c0bcd`](https://github.com/omegga-software/eggseer/commit/54c0bcdf5b3d580d5417c4e2d9eed0fcd3d3f0a6))

- **DL**: Clean up litmodules, datamodules and trainers, make them working
  ([`fb8f2f0`](https://github.com/omegga-software/eggseer/commit/fb8f2f01a88952d0d3e744a8e757ac936073cc93))

- **DL**: Clean up litmodules, datamodules and trainers, make them working
  ([`11affe9`](https://github.com/omegga-software/eggseer/commit/11affe93e07a896bb4f8e0d99e26ca736e83a85b))

- **DL**: Upgrade DL modules
  ([`96e5981`](https://github.com/omegga-software/eggseer/commit/96e59816ab646487bb1632bbd3fb8dc78d030929))

- **KPI**: Clarified variable names in the KPI function, improved data passing to threshold decider,
  optimized sampling
  ([`08a9f8b`](https://github.com/omegga-software/eggseer/commit/08a9f8bde2836a8785f9f62c4a83ddaecf47e184))

- **label**: Added b48-b51 google sheet link and removed unnecessary function
  ([`bc07a2f`](https://github.com/omegga-software/eggseer/commit/bc07a2f9c54ba4864ddf440506610c9fc6f59540))

- **pipeline**: Moved pipeline scripts to core/runs/pipeline
  ([`97227e8`](https://github.com/omegga-software/eggseer/commit/97227e84e2f2cd34268ca7169785f9ff3f7a7c4a))

- **prediciton**: Changed threshold for b49 prediction
  ([`e1de0da`](https://github.com/omegga-software/eggseer/commit/e1de0dac42fe22be0f4f55ef51ad662fc3c96933))

- **time-seires**: Miscellaneous fixes
  ([`1e15578`](https://github.com/omegga-software/eggseer/commit/1e155785015d0601f7521f99f4248b30cec50d2b))

- **time-series**: Remove old time-series processing (pre-interpolation)
  ([`14c9f64`](https://github.com/omegga-software/eggseer/commit/14c9f64645d3d4db6ed0ed07903e8ae8f20eb720))

- **time-series**: Remove old time-series processing (pre-interpolation)
  ([`e724b5a`](https://github.com/omegga-software/eggseer/commit/e724b5a0d4950993c0b452cffb35387fee3b7b3a))

- **time-series**: Removed dependency on processed_config. Remove unused submittion tasks.
  ([`9bbe179`](https://github.com/omegga-software/eggseer/commit/9bbe179ab1f41e23ff55aa96b0e7e9236d26bd32))

- **time-series**: Removed dependency on processed_config. Remove unused submittion tasks.
  ([`03901b6`](https://github.com/omegga-software/eggseer/commit/03901b63d722aeda1f839d62c1498ce63ed08d58))

- **utils**: Moved S3Path class to a separate file.
  ([`77fdf55`](https://github.com/omegga-software/eggseer/commit/77fdf551ae2833baeebdff25a9c407dcab0ec181))

### Features

- Adapt DL datasets to new time series.
  ([`2c20736`](https://github.com/omegga-software/eggseer/commit/2c2073676ea923519fa5a4ee5b0b41b36ce9f414))

- Adapt DL datasets to new time series.
  ([`27b4d23`](https://github.com/omegga-software/eggseer/commit/27b4d230f53bd872abc439fd0bd1246f5aafae01))

- Add configurable unfert_filter_mode for explicit fallback behavior
  ([`10523bd`](https://github.com/omegga-software/eggseer/commit/10523bd9a1a7a56d7a22d697c13b79852ecc301a))

- Add support for torch tensor in prior_adjuster
  ([`3a30614`](https://github.com/omegga-software/eggseer/commit/3a3061442a3454113738d7292bb4229c826c2727))

- Added automated inference script, TS configs for b76 - b84, new models
  ([`8da0ccc`](https://github.com/omegga-software/eggseer/commit/8da0ccc3a024970eb64f4e2ec939ecd1f8205f0d))

- Added automated inference script, TS configs for b76 - b84, new models
  ([`0c0b056`](https://github.com/omegga-software/eggseer/commit/0c0b0566943c4d0a52f8e258b8e762bee8df2a2f))

- Added b90 b91 TS configs. Removed unused config parameters. Added wl_axis_min_nm and
  wl_axis_max_nm parameters to TS configs.
  ([`dabb741`](https://github.com/omegga-software/eggseer/commit/dabb7414f35c0c18d7e9ee4eadea5e7d8752934b))

- Added BCE coefficient to BVAE, added filtering for fertilized eggs in recon dataset
  ([`56bb8da`](https://github.com/omegga-software/eggseer/commit/56bb8daaa53553eec57faeb0515a24964718d0e3))

- Added class factory for sex_predictor
  ([`3b60c30`](https://github.com/omegga-software/eggseer/commit/3b60c3019d59334ad6ba7778b4b40ca136432351))

- Added data_processing as submodule
  ([`9f2c574`](https://github.com/omegga-software/eggseer/commit/9f2c574f89f2781e486f2a89fbd71b633d26ccfe))

- Added DL datamodules, model script, mixture-of-experts library
  ([`0aa490e`](https://github.com/omegga-software/eggseer/commit/0aa490e2c6cfe5c96a1816aa886a49bdc32bbfc4))

- Added DL datasets for predict, reconstruct and both embed+predict
  ([`94e96e0`](https://github.com/omegga-software/eggseer/commit/94e96e00fe830a0f88f5f34d65ad96048c771770))

- Added function to plot calibration curve
  ([`fa859f3`](https://github.com/omegga-software/eggseer/commit/fa859f321ba6a9202780b32cb274fa7792edf75a))

- Added HoiFeatureExtractor. Slimed down daniel processing
  ([`e1a8c97`](https://github.com/omegga-software/eggseer/commit/e1a8c97f3e901fc32b5fa7b9fb36d93e046d0e9c))

- Added hydra submission configs for training and reprocess
  ([`ecb936f`](https://github.com/omegga-software/eggseer/commit/ecb936f0e629160eef12aec3af1cd4a3c2e34762))

- Added label extraction for b89 and b90. Added batch fix router for label extraction.
  ([`9998a5f`](https://github.com/omegga-software/eggseer/commit/9998a5f294ccf41f481e1160e8c0d9a4fb212019))

- Added lightning DataModules for predict, reconstruct and both embed+predict
  ([`b3d23a1`](https://github.com/omegga-software/eggseer/commit/b3d23a15bbd27cfffe16e67017e1522dc567b192))

- Added lightning modules for MoE, BVAE, PatchFiLMLR, SpectralCNN, and the training scripts
  ([`723cbbd`](https://github.com/omegga-software/eggseer/commit/723cbbd75780ac607ae56e5e03bc920ebd282e99))

- Added LightningModules for BaseNetwork, BVAE, BVAE_gating, SpectralCNN. Updated MixtureOfExperts.
  Added checkpoint loading functions.
  ([`8876c71`](https://github.com/omegga-software/eggseer/commit/8876c715c404c52154fc539491674afc9af09ea6))

- Added new trainer module and hydra-based training parameter management
  ([`7e2e3bf`](https://github.com/omegga-software/eggseer/commit/7e2e3bf0696df7de6a085b6bc2a3816613900b02))

- Added peak_finder and find_peak_and_save in time-series processing. Moved
  interpolate_from_RNN_dataset function to the library. Skip AUC filter if skip transmission.
  ([`09fe964`](https://github.com/omegga-software/eggseer/commit/09fe964f0fe4d4a3494e7fe1fbe4a34c0ebdfe2e))

- Added peak_finder and find_peak_and_save in time-series processing. Moved
  interpolate_from_RNN_dataset function to the library. Skip AUC filter if skip transmission.
  ([`df0c35d`](https://github.com/omegga-software/eggseer/commit/df0c35d34bde5a25adf0f05896edd0d148ae39f2))

- Added plotting scripts for raw and RT distributions
  ([`d9eacca`](https://github.com/omegga-software/eggseer/commit/d9eaccacd1bc4d96d08d62e210a2bb57cc52ca3e))

- Added relative transmission plotter for single egg
  ([`fd68899`](https://github.com/omegga-software/eggseer/commit/fd68899a638c7775622fd43d8769f67cf00c9731))

- Added RNN dataset processing. Updated Checkpoint loading, Incorporated Wandb. Added LOBO
  validation option in trainer.
  ([`dc3593d`](https://github.com/omegga-software/eggseer/commit/dc3593d0c353b0e64d95c0f91d68261e0a620498))

- Added script for creating embedddings
  ([`1e4212f`](https://github.com/omegga-software/eggseer/commit/1e4212fa61ac15892a2807d5dc40b315be986b41))

- Added selected_trolley_filter, updated time-series configs
  ([`b81d144`](https://github.com/omegga-software/eggseer/commit/b81d144ba42b8ff88fc22ba0c56eb76ce498d582))

- Added submitter to test log group, and reoragnize submitter config
  ([`5585291`](https://github.com/omegga-software/eggseer/commit/55852916f86dfcaf92a53c18ecf84018394e172e))

- Added torch networks for BaseNetwork, MixtureOfExperts, BVAE_gating, SpectralCNN. Updated BVAE.
  ([`ccae715`](https://github.com/omegga-software/eggseer/commit/ccae7151bba05b1beb8f3963b1e89d3d34f6abed))

- Added trolley-tray map in the dashboard
  ([`19e01c3`](https://github.com/omegga-software/eggseer/commit/19e01c3f639d0430e5fd16beb7e71e8f0f970408))

- Added visualization library for evaluation
  ([`bc8cf98`](https://github.com/omegga-software/eggseer/commit/bc8cf98c650d2961848e04ed929604900275051c))

- Allow dataset caching in TimeSeriesDataManager
  ([`c78a917`](https://github.com/omegga-software/eggseer/commit/c78a9173854c531c48daf0aadfc6fde2cfec5a0c))

- Allow predictor to skip unfertilized prediction. Reorganize predictor hydra config.
  ([`4493df4`](https://github.com/omegga-software/eggseer/commit/4493df493cfb091d78c30a6cecd937df492095c1))

- Batch 50 and 51 predictions
  ([`ea4a904`](https://github.com/omegga-software/eggseer/commit/ea4a904e0e9b0077d315092f48dc9257ea9d174f))

- Contextualized transformer, timeshift transformer, added time-shift data augmentation, new
  training configs
  ([`c5d09b7`](https://github.com/omegga-software/eggseer/commit/c5d09b7e875206a839b51463b30c4f3668784d3c))

- Contextualized transformer, timeshift transformer, added time-shift data augmentation, new
  training configs
  ([`6c93375`](https://github.com/omegga-software/eggseer/commit/6c933758285c6520d8947f7eb01185be1981f40f))

- Created label extraction pipeline. created egg_info extraction pipeline. Moved obsolete script to
  archive
  ([`6539827`](https://github.com/omegga-software/eggseer/commit/6539827c49919c003897d8999ca93d467b2e8ff2))

- Fast interpolation and reorganize pipeline
  ([`8e0231c`](https://github.com/omegga-software/eggseer/commit/8e0231cc495af8d534f11b09d583c03d501c2f2c))

- Fast interpolation and reorganize pipeline
  ([`5f017dc`](https://github.com/omegga-software/eggseer/commit/5f017dc22c9f66c946d9c450170dac706b1b2874))

- Full-polars pipeline WIP. Fixed missing predictions (by including inttime=0.0). Added pipeline to
  recompute relative transmision.
  ([`642705a`](https://github.com/omegga-software/eggseer/commit/642705a4edaf617d5fcd5421872657b4ccbfb435))

- Implemented Averaged Teflon in time-series processing
  ([`8767b0b`](https://github.com/omegga-software/eggseer/commit/8767b0bf079f7df0206744b8ccaee4c1ea5de1ab))

- Implemented evaluation pipeline
  ([`18af7d0`](https://github.com/omegga-software/eggseer/commit/18af7d0bafb3306e73701e3ddcab434b144620c5))

- Initilized new polars-based time-series-processing library. WIP
  ([`ceffbb0`](https://github.com/omegga-software/eggseer/commit/ceffbb0ec03c8ef6d8c7c67f5a44a2c4e1dcaddd))

- Initilized new polars-based time-series-processing library. WIP
  ([`76056c2`](https://github.com/omegga-software/eggseer/commit/76056c26364e84996203ab224b435f18d61f8771))

- Introduce submitter module
  ([`0287dbe`](https://github.com/omegga-software/eggseer/commit/0287dbe1bc59990fc4b1b80f70b9f2cbf53b0a0e))

- Introduced alignment between pred and embed egg data with intersection
  ([`46b1f22`](https://github.com/omegga-software/eggseer/commit/46b1f220e48a127b6e24af233be64049f7078de2))

- Keep the sex and sex_annotation coordinates for consistency even there is no label.
  ([`bbafbd1`](https://github.com/omegga-software/eggseer/commit/bbafbd148ceeee677751704ead7910e1ba5c0d28))

- Moved most computations on validation_end to torch and gpu. Added support for multi-target-domain
  metric logging
  ([`119676c`](https://github.com/omegga-software/eggseer/commit/119676c94ae5edda7ba2a65badc99890a2e57911))

- Multi-page app for eggseer dashboard
  ([`16037e1`](https://github.com/omegga-software/eggseer/commit/16037e1a40b92a67c37218a4a85383fc24809d8b))

- New module definitions for transformer network. Updated datasets and datamodules. Added trainer
  configs for transformer, patchy, daniel LR evaluation.
  ([`dad376a`](https://github.com/omegga-software/eggseer/commit/dad376a1bf12a5e89bd77923f3c6b3dda5f0f910))

- Rescaled relative transmission plot. Refactors core.utils. Added brown eggs configs
  ([`da9d13a`](https://github.com/omegga-software/eggseer/commit/da9d13ab5a97d84360c70ee5475c1c50f43d5af9))

- Supported task submission to the omegga-ml-ops cluster with GPU-enabled EC2 instance
  ([`8284d96`](https://github.com/omegga-software/eggseer/commit/8284d96bf080fec8fcd27eb2067244d44f3c89c9))

- Traning configs for b81-84
  ([`b9fba6e`](https://github.com/omegga-software/eggseer/commit/b9fba6eaaad25812383d7896dc3a2ea9dcd95359))

- Traning configs for b81-84
  ([`36d75a5`](https://github.com/omegga-software/eggseer/commit/36d75a50dd70021e8e3443193ab9885943c6cecd))

- Update evaluation script to be more operational
  ([`859052f`](https://github.com/omegga-software/eggseer/commit/859052f9e70c3967825878506994df8df8f09312))

- **aws**: Added showing public ip in the submitter
  ([`2dc7b5a`](https://github.com/omegga-software/eggseer/commit/2dc7b5a9392eb606451628fb9897cc9ff537f6e2))

- **config**: Added load() method for predictor config
  ([`618099c`](https://github.com/omegga-software/eggseer/commit/618099cd549b5492c3953c0eb91e99dfe7377d97))

- **config**: Added time-series configs for b67-b70, added AvgTeflon analysis configs. Added
  prediction configs. Updated b66 sex label google sheet config
  ([`b8b3cdf`](https://github.com/omegga-software/eggseer/commit/b8b3cdf1c508e0561d4e3d2d97b185d55d9f9393))

- **configs**: Added pipeline run configs
  ([`cc285b1`](https://github.com/omegga-software/eggseer/commit/cc285b11fc012b60e48b76c3bc8b1aed8ab98ec9))

- **configs**: Added t_start_day override to base pipeline config
  ([`7fd7d98`](https://github.com/omegga-software/eggseer/commit/7fd7d98699e58705e39a52741b006907fb955b39))

- **dashboard**: Added a page for showing measurement count. Added a common library for widget
  placement.
  ([`b53448b`](https://github.com/omegga-software/eggseer/commit/b53448bea25567657814106c068fb45d70544a5b))

- **dashboard**: Added automatic caching. Corrected egg-female ratio to use 90% discount. Added
  summary count in Threshold decider. Added display of last submitted parameters and summary
  ([`1e19a95`](https://github.com/omegga-software/eggseer/commit/1e19a95e7d7166488363c5e707c9490633d04776))

- **dashboard**: Added automatic caching. Corrected egg-female ratio to use 90% discount. Added
  summary count in Threshold decider. Added display of last submitted parameters and summary
  ([`8b170ad`](https://github.com/omegga-software/eggseer/commit/8b170ad6d59a9d471ca53c3189b8c28fe56489e7))

- **dashboard**: Added new page for clustering plotting
  ([`09c31b8`](https://github.com/omegga-software/eggseer/commit/09c31b89c4a33e38b023e19b1415afda64bf27b9))

- **dashboard**: Added page for manual fertile eggs selection
  ([`62bb444`](https://github.com/omegga-software/eggseer/commit/62bb4448a94902669f25c1048276bb32526b3977))

- **dashboard**: Added probability_adjuster for temperature adjustment
  ([`1c00270`](https://github.com/omegga-software/eggseer/commit/1c00270994e0d2f0660d3be27e8b205fdbe7f002))

- **dashboard**: Added showing measurement start and end datetime
  ([`1b5979a`](https://github.com/omegga-software/eggseer/commit/1b5979ab5494e8a09487a685cdfa86b0c41366f9))

- **dashboard**: Added temperature term to simulate lower model accuracy. fixed threshold index bug.
  ([`9f541b4`](https://github.com/omegga-software/eggseer/commit/9f541b4a852d7c168c407eeffa01d040212c8a8a))

- **dashboard**: Added View Embryonic Timelines page. fixed minor bugs.
  ([`6b41699`](https://github.com/omegga-software/eggseer/commit/6b41699042d8c272517c0ef8bb926d1df4076637))

- **dashboard**: Added View Embryonic Timelines page. fixed minor bugs.
  ([`3c81f47`](https://github.com/omegga-software/eggseer/commit/3c81f47f0ff931b181a7d691144f4f94323d95f0))

- **dashboard**: Enable pedigree trolley exclusion in threshold decider. Show predicted
  probabilities. Updated configs in fertilized eggs selections.
  ([`2bd6e40`](https://github.com/omegga-software/eggseer/commit/2bd6e40380d75e011d8cdf37e964a0810be8998e))

- **DL**: Added beta-VAE module
  ([`7407841`](https://github.com/omegga-software/eggseer/commit/74078411f691bd02b9b6fa55bfb293d24540e78c))

- **DL**: Added TensorboardLogLoader
  ([`c68dd09`](https://github.com/omegga-software/eggseer/commit/c68dd094e54cd87344ad00f4158c3cb6a66b5925))

- **DL**: Added training scripts
  ([`f3755b1`](https://github.com/omegga-software/eggseer/commit/f3755b1964cded9d5b5a9e53c0f30807a14e6573))

- **DL**: Training scripts, datasets, data modules, network modules
  ([`d2acdd1`](https://github.com/omegga-software/eggseer/commit/d2acdd1a3f70ac49e6e000b5a7baa08552d0d665))

- **feat**: Added sampling data library to speed up unique values determination. Speed-up dataframe
  download using lazy computation.
  ([`e0835d4`](https://github.com/omegga-software/eggseer/commit/e0835d43e1c1768ace14034754c4cba73b83c967))

- **labels**: Added sex-label-converter. added label extraction for b47.
  ([`b6c369e`](https://github.com/omegga-software/eggseer/commit/b6c369e77b0dbfa03f10a9387f418dbe3240bf94))

- **labels**: Replaced eval_flag by label_exist config parameter. Added sex_annotation data. Added
  label appender to time-series processing
  ([`6715eca`](https://github.com/omegga-software/eggseer/commit/6715eca4648e9bc6fa7c6a04e55a7e31a73b1e55))

- **pipeline**: Added auto_t_start option to detect starting time automatically
  ([`cfd4e77`](https://github.com/omegga-software/eggseer/commit/cfd4e7717023a815f9d363b930554917f61a8bda))

- **prediction**: Added writing config to s3
  ([`1da74a7`](https://github.com/omegga-software/eggseer/commit/1da74a779c4b9e0531d3c7e836073ac02da4c798))

- **time-series**: Added support for multi-source datasets
  ([`4c73d3a`](https://github.com/omegga-software/eggseer/commit/4c73d3a66fd409d6f15780f34906ff47b237350f))

- **time-series**: Remove config requirements for interpolation parameters
  ([`8368f4c`](https://github.com/omegga-software/eggseer/commit/8368f4cc3c8cf87e1ba2e48539d87011ad3e41cf))

- **time-series**: Remove config requirements for interpolation parameters
  ([`27e0e45`](https://github.com/omegga-software/eggseer/commit/27e0e454c5902601c69878a533459e343b5116dc))

- **time-series configs**: Added DKW configs for b50 and b51 prediction
  ([`892acc7`](https://github.com/omegga-software/eggseer/commit/892acc79d1d906ee9477f29293da71e6306a2423))

- **ts-configs**: Added b55 and b56.
  ([`fa7d4d5`](https://github.com/omegga-software/eggseer/commit/fa7d4d5008f38fb30c0c33b5f0c4a9fc2c2e8446))

### Refactoring

- To new interpolation library location
  ([`c22b0e0`](https://github.com/omegga-software/eggseer/commit/c22b0e09a166aa060cdfffecc6853cd916f080d2))

- To new interpolation library location
  ([`a02780c`](https://github.com/omegga-software/eggseer/commit/a02780cb8f3afdbfbf28d720143977941e38093b))

- **prediction**: Rename new_prediction to prediction, and remove the old library.
  ([`be8d760`](https://github.com/omegga-software/eggseer/commit/be8d760744e2c2c9e2c828f0c1496b7780502e41))

- **prediction**: Rename new_prediction to prediction, and remove the old library.
  ([`7e67d1a`](https://github.com/omegga-software/eggseer/commit/7e67d1a0b5a6df38ebb171fe748f3e2cf9906c02))


## v3.0.0 (2025-08-28)

### Bug Fixes

- Remove accidentally added changelog of an unreleased update
  ([`65f48da`](https://github.com/omegga-software/eggseer/commit/65f48dabea18daeb2e791ba58c5ff83370ee7b32))

- Remove printing missing variable
  ([`12d53ed`](https://github.com/omegga-software/eggseer/commit/12d53ed48e9c3f75ac9beaf6b2de66db7fa6066d))

- **analysis**: Fixed typos and wrong parameters
  ([`f378333`](https://github.com/omegga-software/eggseer/commit/f3783332fd61d8f77f999c9a3b1546afea7acdfd))

- **time-series**: Added chunk sizes to xarray
  ([`c534294`](https://github.com/omegga-software/eggseer/commit/c534294683ede1e598e0d4b62ec68f8c4f074396))

- **time-series**: Allow eggs with partial is_no_measurement data to survive the filtering
  ([`de9cc31`](https://github.com/omegga-software/eggseer/commit/de9cc31ce6d5ca420371e618255b5ba1b3df1ef8))

- **time-series**: Control flow bug
  ([`e35b9b4`](https://github.com/omegga-software/eggseer/commit/e35b9b4144c1a83dea8f07861844e58952f7042e))

- **time-series**: Fixed control flow bug
  ([`695e598`](https://github.com/omegga-software/eggseer/commit/695e5985b0a947d295a9e40cf2b9413ec5dbbeb1))

### Chores

- Added helper scripts
  ([`b269612`](https://github.com/omegga-software/eggseer/commit/b269612ae5b9ad0e30970020d62db2d68f57bcee))

- Allow max_iters parameter to pass through to logistic regression
  ([`f2725ac`](https://github.com/omegga-software/eggseer/commit/f2725ac9483f59d3cbdb42065f266279022952c5))

- Better visuals and higher tick resolution for KPI graphs
  ([`883ec7e`](https://github.com/omegga-software/eggseer/commit/883ec7e4f82126bd753f87ce7af5c689eaf08f55))

- Changed the folder name prediction_pipeline to core
  ([`6935eeb`](https://github.com/omegga-software/eggseer/commit/6935eeb2644e43386a18a368ad0ecf8001344d5f))

- Fixed csv_path bug in thresholder.main and added semantic release to requirements
  ([`f039c3b`](https://github.com/omegga-software/eggseer/commit/f039c3b5e07da8f08c9364f0c530bd0035170d7a))

- Modularized helper scripts
  ([`033d773`](https://github.com/omegga-software/eggseer/commit/033d7732b70e85c23193fc86f8d8faac9da18f42))

- Record minor changes in script parameters
  ([`893e063`](https://github.com/omegga-software/eggseer/commit/893e063cf0a8add3146465c92c820f25f606471d))

- Removed unnecessary 'task' module
  ([`ae9783f`](https://github.com/omegga-software/eggseer/commit/ae9783fa0de41b8a6f29e89b6ec9cd80cfb7ce77))

- Reorganize the folder of the new time-series module
  ([`4e1b193`](https://github.com/omegga-software/eggseer/commit/4e1b1934a89576424383c26b3ebc018bf1fcc5ce))

- Upgrade dask version, removed obsolete functions in core.__init__.py, added storing duplicate
  reprocessed dataset, adjusting script parameters
  ([`4228305`](https://github.com/omegga-software/eggseer/commit/4228305d37985b72dd5186e83e59d4481a14b2a2))

- **configs**: Added filter_nonzero_offset_error and b45 b46 configs
  ([`89dcfe4`](https://github.com/omegga-software/eggseer/commit/89dcfe4b8e4e200b3a979ec0c8d7281cd0c20915))

- **configs**: Added the parameter 'label_exist' to time-series configs
  ([`d8c54b5`](https://github.com/omegga-software/eggseer/commit/d8c54b5581af98f39b466b464ac54630355e5f74))

- **dependency**: Added Hydra dependency
  ([`40f575f`](https://github.com/omegga-software/eggseer/commit/40f575fe707aad91ce7b65059f5f7ddd7a0ba5d6))

- **dependency**: Added umap-learn=0.5.9.post2 and downgraded numpy to 2.2.6
  ([`4549459`](https://github.com/omegga-software/eggseer/commit/45494591da139d98152f2cfe942cea470ed11b8c))

- **docker**: Added xarray dependency to the docker build
  ([`33b4ee1`](https://github.com/omegga-software/eggseer/commit/33b4ee17401a670c94fc736e76353bf68f147e03))

- **prediction**: Adjusted pipeline scripts and tools for b47 and b48 predictions
  ([`352cac8`](https://github.com/omegga-software/eggseer/commit/352cac87258aab9b452dd8b2fe2f7659ab2566f9))

- **prediction**: Created predictor module and predictor config
  ([`fee274b`](https://github.com/omegga-software/eggseer/commit/fee274bdb60ca99a930aa7fcd4107a6e6a872e26))

- **prediction**: Further separation in the unfertilized prediction in the predictor
  ([`9374803`](https://github.com/omegga-software/eggseer/commit/93748031f55035b3908ee2809f5a30e261799349))

- **prediction**: More descriptive error handling for threshold value
  ([`3a2a292`](https://github.com/omegga-software/eggseer/commit/3a2a292a6d1dfd4237386fad7e54ec7c5bcbd340))

- **time-series**: Improve find_existing_dataset
  ([`aeeec7b`](https://github.com/omegga-software/eggseer/commit/aeeec7b8c6b9c49577f467b062cca4df944f4971))

- **time-series**: Modularized time-series IO
  ([`656dc65`](https://github.com/omegga-software/eggseer/commit/656dc657d8e3212f38f5e5bfbfe381127e3d0047))

- **time-series**: Moved wavelength trimmer into time-series processing
  ([`9f120da`](https://github.com/omegga-software/eggseer/commit/9f120da9f52521de35b851cc0f7ea705f52de1c8))

- **time-series**: Remove chunking since there is no use case so far.
  ([`883abe7`](https://github.com/omegga-software/eggseer/commit/883abe7bafa6e388ba32e0a6dc5b92b494147405))

- **utils**: Make .name() a property
  ([`b392b40`](https://github.com/omegga-software/eggseer/commit/b392b40a2a8d7875b02c5fd71f71c94e2afeffd0))

### Features

- Added accessor module
  ([`8d815be`](https://github.com/omegga-software/eggseer/commit/8d815be2c24457b7fe349a3fbadd65b6f2547710))

- Added analyzer module
  ([`8a59c1e`](https://github.com/omegga-software/eggseer/commit/8a59c1e1542fcb346bcc0f167179bc597c0183b3))

- Label extraction for batch 44
  ([`c6214f3`](https://github.com/omegga-software/eggseer/commit/c6214f30942aea7efbecc1f204aa4876db4e5aff))

- **app**: Initialize separate dockerfile for the thresholding widget
  ([`982988f`](https://github.com/omegga-software/eggseer/commit/982988f3d5c647800ac1b3ce431eff63bdc20952))

- **configs**: Added b47 and b48 configs for prediction
  ([`a019cf8`](https://github.com/omegga-software/eggseer/commit/a019cf80b1923916317bd02e892b1732a107cf0c))

- **configs**: Added dictionary output for processed_config class
  ([`ea66f07`](https://github.com/omegga-software/eggseer/commit/ea66f07c096b4438f54d58f115a7badcc1df3eff))

- **configs**: Added new pydantic and omegaconf based config
  ([`93e7d45`](https://github.com/omegga-software/eggseer/commit/93e7d45f1024ba3929d7baaab0c754403864a0f4))

- **configs**: Added time-series configs for batch 44
  ([`6442484`](https://github.com/omegga-software/eggseer/commit/6442484e76ef62dbd24e8611f076d3a5e7ae47c6))

- **configs**: Fully deployed and tested config system
  ([`ed3a61b`](https://github.com/omegga-software/eggseer/commit/ed3a61b309f2a6bd4a920faa114a0d112f56b64b))

- **configs**: Moved old config structure to legacy
  ([`47cf00d`](https://github.com/omegga-software/eggseer/commit/47cf00dd170a6f982abcdc34e837235689723681))

- **dependency**: Added pydantic for config validation
  ([`ec1ca3b`](https://github.com/omegga-software/eggseer/commit/ec1ca3bbddee1b6aab9ad8237a748cfaa07a106d))

- **dependency**: Added zarr package to dockerfile
  ([`2f83a7f`](https://github.com/omegga-software/eggseer/commit/2f83a7ffba1100a3249a9df7b8f65e1984599617))

- **label**: Label extraction for batch 43
  ([`0977512`](https://github.com/omegga-software/eggseer/commit/09775125650b72a102024434d02e43fd8606fd43))

- **log**: Improve log message visibility with square brackets.
  ([`2a9d5e7`](https://github.com/omegga-software/eggseer/commit/2a9d5e7ef072fad336159e954d1cb1eae323d5bf))

- **post-prediction**: Separate adjuster and thresholder
  ([`cd3eb86`](https://github.com/omegga-software/eggseer/commit/cd3eb86d73c41c1e922a26f60267b2966f7314a1))

- **pre-label**: Added umap clustering method for unsupervised unfertilized classification
  ([`f9ba54e`](https://github.com/omegga-software/eggseer/commit/f9ba54e0f07282674e67f932331fea91f76fbf34))

- **pre-label**: Support using labels in plot_predicted_probabilities_histogram() function
  ([`1a18862`](https://github.com/omegga-software/eggseer/commit/1a18862c9e12a63be969be104f6933e711c7c77b))

- **prediction**: Added pipeline module and use egg dataset as time-series output
  ([`5373ad3`](https://github.com/omegga-software/eggseer/commit/5373ad307b0cd7012f7ab84ae867d4e1c054c0f7))

- **prediction**: Added scripts for b47 b48 predictions
  ([`d3e9839`](https://github.com/omegga-software/eggseer/commit/d3e9839314828a079fefb3fd9d4dc98bbed9eabf))

- **prediction**: Added shipper module for result shipment
  ([`f9babf2`](https://github.com/omegga-software/eggseer/commit/f9babf2d9868f391fdf323a7599d1085ad032b55))

- **prediction**: One-off scripts for prediction and parameter search for b43 b45 b46
  ([`571933c`](https://github.com/omegga-software/eggseer/commit/571933ca41f94d2ac160a94ee7b6eb4fc83224e2))

- **thresholder**: Added thresholder widget
  ([`9a6f5c1`](https://github.com/omegga-software/eggseer/commit/9a6f5c1676228b97d85870e8c2565e531fb7fe1a))

- **time-series**: Added filter for offset errors
  ([`2a43cd4`](https://github.com/omegga-software/eggseer/commit/2a43cd42480a2b6a88c16a29a670a17e555665e6))

- **time-series**: Adopted xarray and zarr for storage of time-series processed dataset
  ([`4284690`](https://github.com/omegga-software/eggseer/commit/4284690362d82e3828d06050c83c4d663aa8c615))

- **time-series**: Inject batch information getting in time-series processing
  ([`67a2e1a`](https://github.com/omegga-software/eggseer/commit/67a2e1a6f6c43ddef24eab530e79ee4c7068e7cb))

- **time-series**: Parameterize grouping column for relative transmission
  ([`be0569d`](https://github.com/omegga-software/eggseer/commit/be0569dd36e935478fd55c05165de24979c01a09))

- **time-series**: Reference to and deploy the new time-series
  ([`6da448b`](https://github.com/omegga-software/eggseer/commit/6da448b6a5e10eabb3a1e2b18e098f32b0fa8c73))


## v2.1.0 (2025-08-08)

### Bug Fixes

- Corrected boolean condition in lilo head-swap fix
  ([`66dd3d4`](https://github.com/omegga-software/eggseer/commit/66dd3d475cc5d4aca78f0cc34205b0ff533548d8))

- **container**: Home environment variable available via symlink, thus abolishing docker-compose
  ([`0cc0e89`](https://github.com/omegga-software/eggseer/commit/0cc0e896909f702966955e6a63983aaedb4a776b))

- **devcontainer**: Mount the docker daemon
  ([`195c0b6`](https://github.com/omegga-software/eggseer/commit/195c0b612a2d39f6867b876262c97c6be15dea59))

- **git**: Corrected invalid parameter branches=[...] in pyproject.toml
  ([`72c5047`](https://github.com/omegga-software/eggseer/commit/72c50475f6cbbe9103ddb660f33512ea634bf04e))

- **time-series**: Fixing bug induced by adding egg_id in sex_labels .csv
  ([`d69b3de`](https://github.com/omegga-software/eggseer/commit/d69b3de63daaf4e7cb5607da9fe4c4f9580dfe78))

### Chores

- Added some one-off script for checking the offsets
  ([`23f76d3`](https://github.com/omegga-software/eggseer/commit/23f76d32e4228dd0b2b7ca986749909070dd09c7))

- Avoid copying everything from project directory to docker
  ([`c784dd3`](https://github.com/omegga-software/eggseer/commit/c784dd30aec87790aafc228ed20849dd57066ae6))

- Avoid copying everything from project directory to docker
  ([`2ab5e04`](https://github.com/omegga-software/eggseer/commit/2ab5e04693ab283acb47dbdcc640a253569f2055))

- Extend git ignore to all *logs* folders
  ([`c784dd3`](https://github.com/omegga-software/eggseer/commit/c784dd30aec87790aafc228ed20849dd57066ae6))

- Extend git ignore to all *logs* folders
  ([`8409c3b`](https://github.com/omegga-software/eggseer/commit/8409c3bc444807ad4fd2fbf27c91c6fcfee55d0c))

- Moved lilo fix source function to utils to avoid potential circular import
  ([`7c056fa`](https://github.com/omegga-software/eggseer/commit/7c056fa743d5a1774abff40995544bd4691af52f))

- Operational update for b44 prediction and mscellaneous formatting
  ([`52387b9`](https://github.com/omegga-software/eggseer/commit/52387b9739e011f5cb2ee9ef92f87ed24304aca4))

- Plot raster for batch 45
  ([`9631275`](https://github.com/omegga-software/eggseer/commit/9631275595704be5252ef7bee68cb5093c5ca1c4))

- Rearrange helper scripts for more convenience
  ([`6b28b72`](https://github.com/omegga-software/eggseer/commit/6b28b72e3ae1b87ee92eb69a45335052d9970b4b))

- Remove unused file
  ([`e46a785`](https://github.com/omegga-software/eggseer/commit/e46a785c719617746a9f6997c46b4f22780c64e3))

- Style and formating
  ([`53e60ef`](https://github.com/omegga-software/eggseer/commit/53e60ef5e5e07877391a2531c0d8b5eb9cfd1c02))

- Type checking
  ([`9e96a6f`](https://github.com/omegga-software/eggseer/commit/9e96a6f407bd8bbe9708111daaa20b3c5f17c9dc))

- Updating cheatsheet for improving convenience
  ([`c784dd3`](https://github.com/omegga-software/eggseer/commit/c784dd30aec87790aafc228ed20849dd57066ae6))

- Updating cheatsheet for improving convenience
  ([`377150b`](https://github.com/omegga-software/eggseer/commit/377150b1a6a35ec38409bad266109047c1979ba4))

- **configs**: Added b43, b44, b44_8ms_SANDY configs
  ([`d3d2bb6`](https://github.com/omegga-software/eggseer/commit/d3d2bb61e20bb5262b2ef03a75d270dc2e83570e))

- **configs**: Added b45 time-series configs
  ([`0688cd1`](https://github.com/omegga-software/eggseer/commit/0688cd1e31fb9892c895c707d309848f2172d31b))

- **git**: Include release configs based on python semantic release
  ([`3ee2746`](https://github.com/omegga-software/eggseer/commit/3ee2746e06c4bb2ac4c8bed87cf6cc07c300706d))

- **gitignore**: Ignore .zarr data directories
  ([`d4c334b`](https://github.com/omegga-software/eggseer/commit/d4c334bc0c22dbc2a676837515598b4714ccf5c5))

### Code Style

- Formating
  ([`68fa325`](https://github.com/omegga-software/eggseer/commit/68fa325deffafd90875daa987eae609eb94809bd))

- Formatting
  ([`e2af993`](https://github.com/omegga-software/eggseer/commit/e2af9939ad837b0923bb385331ad0abc15094d7c))

- Formatting
  ([`304c7b0`](https://github.com/omegga-software/eggseer/commit/304c7b056d3dd932619ffc832b17b2baaf013ea0))

- Formatting
  ([`ef6b802`](https://github.com/omegga-software/eggseer/commit/ef6b80242dff97f88cb718a97fc47c5486cb1a71))

- Formatting
  ([`cacaa5f`](https://github.com/omegga-software/eggseer/commit/cacaa5f2f7487636757e1244cdbdb0610fd734f3))

- **time-series**: Formatting
  ([`67dee97`](https://github.com/omegga-software/eggseer/commit/67dee9724a5ed5b39fa1757be3ecaf5d0b427265))

### Documentation

- **analysis**: Add analysis script for evaluating supervised unfertilized prediction using b42 and
  b43 clear/expired labels
  ([`0194f8e`](https://github.com/omegga-software/eggseer/commit/0194f8e8fb8ce9aa51f385af0511ea6092b0bb76))

### Features

- Added multi-batch and contextualization support for pytorch datasets, models, and libraries
  ([`c784dd3`](https://github.com/omegga-software/eggseer/commit/c784dd30aec87790aafc228ed20849dd57066ae6))

- Added multi-batch and contextualization support for pytorch datasets, models, and libraries
  ([`4054257`](https://github.com/omegga-software/eggseer/commit/4054257433762c7af3314c3e80bd0278e2d835a8))

- Added multiplicative scatter correction in library and analysis script
  ([`c784dd3`](https://github.com/omegga-software/eggseer/commit/c784dd30aec87790aafc228ed20849dd57066ae6))

- Added multiplicative scatter correction in library and analysis script
  ([`615c305`](https://github.com/omegga-software/eggseer/commit/615c305783d659e5be4acfd2c053aedb0982f166))

- Added plotting for unsupervised unfert prediction
  ([`c784dd3`](https://github.com/omegga-software/eggseer/commit/c784dd30aec87790aafc228ed20849dd57066ae6))

- Added plotting for unsupervised unfert prediction
  ([`b3fa690`](https://github.com/omegga-software/eggseer/commit/b3fa690159a3740a7856d29b6bf8df554386013f))

- Added script for polling DL training logs from s3
  ([`c784dd3`](https://github.com/omegga-software/eggseer/commit/c784dd30aec87790aafc228ed20849dd57066ae6))

- Added script for polling DL training logs from s3
  ([`fbd40cf`](https://github.com/omegga-software/eggseer/commit/fbd40cf2c87666bf10b22c2578b0f4903d091a2d))

- Adding docker-compose and env for dev-container
  ([`c784dd3`](https://github.com/omegga-software/eggseer/commit/c784dd30aec87790aafc228ed20849dd57066ae6))

- Adding docker-compose and env for dev-container
  ([`3fcc4c5`](https://github.com/omegga-software/eggseer/commit/3fcc4c592f83c02d70966ee49a79c8d32114f8e2))

- Configs and code for processing b42-b43
  ([`c784dd3`](https://github.com/omegga-software/eggseer/commit/c784dd30aec87790aafc228ed20849dd57066ae6))

- Configs and code for processing b42-b43
  ([`1f35108`](https://github.com/omegga-software/eggseer/commit/1f351080c66032ece332d6a7328d903587039aa9))

- Include deep learning utils in requirements.txt
  ([`c784dd3`](https://github.com/omegga-software/eggseer/commit/c784dd30aec87790aafc228ed20849dd57066ae6))

- Include deep learning utils in requirements.txt
  ([`74d7fdd`](https://github.com/omegga-software/eggseer/commit/74d7fdd3199f6d48dbf53cc7a26332da40db0195))

- Include pre-commit set-up
  ([`c784dd3`](https://github.com/omegga-software/eggseer/commit/c784dd30aec87790aafc228ed20849dd57066ae6))

- Include pre-commit set-up
  ([`e9939c9`](https://github.com/omegga-software/eggseer/commit/e9939c94dd3f489cc95def7b3edacaef8785f45a))

- More detailed logging of whether the timeseires files were found
  ([`c784dd3`](https://github.com/omegga-software/eggseer/commit/c784dd30aec87790aafc228ed20849dd57066ae6))

- More detailed logging of whether the timeseires files were found
  ([`8d0eb59`](https://github.com/omegga-software/eggseer/commit/8d0eb5906a473213977457e17ffaf66b10bb77b2))

- New time-series processing fully deployed, after confirming it generates the same egg_df
  ([`f531e2f`](https://github.com/omegga-software/eggseer/commit/f531e2fe3e28149b617678da1b48975d383f564d))

- Unsupervised DICA (UDICA)
  ([`c784dd3`](https://github.com/omegga-software/eggseer/commit/c784dd30aec87790aafc228ed20849dd57066ae6))

- Unsupervised DICA (UDICA)
  ([`b2bf782`](https://github.com/omegga-software/eggseer/commit/b2bf782a5a663868aa09be6c590f751334f06c29))

- Update the time-normalized unfert prediction to use 2D PC clustering
  ([`9f8d7d8`](https://github.com/omegga-software/eggseer/commit/9f8d7d8de814372c70bfcafcf4b8ad7561c1f88f))

- **DL,devcontainer,precommit**: Added deep learning libraries. added dev-container. added
  precommit.
  ([`c784dd3`](https://github.com/omegga-software/eggseer/commit/c784dd30aec87790aafc228ed20849dd57066ae6))

- **label**: Introduce label extraction module, but without backward compatibility
  ([`e8d93f3`](https://github.com/omegga-software/eggseer/commit/e8d93f30bb070db4a2af93e53bbeca7e2259f863))

- **log**: Let set_logger return existing logger if exists
  ([`aca717a`](https://github.com/omegga-software/eggseer/commit/aca717ae69678c4430341f16e0e0d73f5c97a3a5))

- **log**: Print arguments from prediction_pipeline_main
  ([`d227f71`](https://github.com/omegga-software/eggseer/commit/d227f71419ff293d42594e827b43859cc300f71b))

- **operation**: One-off unfertilized prediction script for batch 44
  ([`6b39cb2`](https://github.com/omegga-software/eggseer/commit/6b39cb2d54022c5d96a42413c2212b26efef4c07))

- **time-series**: Added test and output comparison scripts to ensure that the new-time-series
  processing works
  ([`77d4aa8`](https://github.com/omegga-software/eggseer/commit/77d4aa8c1738008ea8cdfca7f9cd1bd38aa65a74))

- **time-series**: Restructure the time-series processing in a new module folder
  ([`bd19f54`](https://github.com/omegga-software/eggseer/commit/bd19f54aaebf6009aff5a3d485fc8c19045cde15))

- **time-series,configs**: Higher cycle time
  ([#82](https://github.com/omegga-software/eggseer/pull/82),
  [`36f3200`](https://github.com/omegga-software/eggseer/commit/36f32007ca2ad78f40c5691bda8cda26d090346b))

### Refactoring

- Update paths from /omegga-data to /data to align with team conventions
  ([`c784dd3`](https://github.com/omegga-software/eggseer/commit/c784dd30aec87790aafc228ed20849dd57066ae6))

- Update paths from /omegga-data to /data to align with team conventions
  ([`3aeb9fd`](https://github.com/omegga-software/eggseer/commit/3aeb9fdf055e45ab8ae6767129416838311d0897))


## v2.0.2 (2025-07-15)


## v2.0.1 (2025-07-15)


## v2.0.0 (2025-07-08)


## v1.1.1 (2025-06-16)


## v1.1.0 (2025-06-12)


## v1.0.0 (2025-06-04)


## v1.0.0-alpha.6 (2025-03-18)


## v1.0.0-alpha.5 (2025-02-26)


## v1.0.0-alpha.4 (2025-02-05)


## v1.0.0-alpha.3 (2025-01-15)


## v1.0.0-alpha.2 (2024-12-17)


## v1.0.0-alpha.1 (2024-12-03)

- Initial Release

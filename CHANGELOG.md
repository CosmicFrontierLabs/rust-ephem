# Changelog

## [0.19.2](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.19.1...v0.19.2) (2026-12-02)


### Performance Improvements

* screen and thread native batch constraint masks ([#239](https://github.com/CosmicFrontierLabs/rust-ephem/issues/239)) ([bf84c02](https://github.com/CosmicFrontierLabs/rust-ephem/commit/bf84c02c698dfb207fe4558f59c09f9c1bb78e79))
* speed up CubeCL masks and fuse combined constraints ([#240](https://github.com/CosmicFrontierLabs/rust-ephem/issues/240)) ([25c9629](https://github.com/CosmicFrontierLabs/rust-ephem/commit/25c9629f7ca20f90c7c35e78a85a7e20ea111f33))

## [0.19.1](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.19.0...v0.19.1) (2026-11-29)


### Bug Fixes

* make wheel GPU runtime check robust on x86-64 macOS ([#237](https://github.com/CosmicFrontierLabs/rust-ephem/issues/237)) ([ccb30d2](https://github.com/CosmicFrontierLabs/rust-ephem/commit/ccb30d282194f0b4655967feecaae91a198c8458))

## [0.19.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.18.0...v0.19.0) (2026-11-29)


### Features

* add optional GPU acceleration for batched constraint evaluation ([#236](https://github.com/CosmicFrontierLabs/rust-ephem/issues/236)) ([a4ffdb2](https://github.com/CosmicFrontierLabs/rust-ephem/commit/a4ffdb29e82be954fc83e16d77b51ca0759b19ad))
* make parallelism tuneable ([#234](https://github.com/CosmicFrontierLabs/rust-ephem/issues/234)) ([74fea64](https://github.com/CosmicFrontierLabs/rust-ephem/commit/74fea64304530277367d93f0c6f74afcc9e3e721))

## [0.18.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.17.0...v0.18.0) (2026-11-25)


### Features

* add evaluate_grid ([#225](https://github.com/CosmicFrontierLabs/rust-ephem/issues/225)) ([5577b78](https://github.com/CosmicFrontierLabs/rust-ephem/commit/5577b78c43a4038f9fddcf2f2cea02a74b284af9))
* body states and target directions at arbitrary times, geometric or apparent ([#227](https://github.com/CosmicFrontierLabs/rust-ephem/issues/227)) ([#231](https://github.com/CosmicFrontierLabs/rust-ephem/issues/231)) ([3ba8ced](https://github.com/CosmicFrontierLabs/rust-ephem/commit/3ba8ced1c2fd32fd6cea05214f7cfd7310baea95))
* roll offsets, per-target summaries, astropy times, several bodies per call, and labels ([#229](https://github.com/CosmicFrontierLabs/rust-ephem/issues/229)) ([bbfd76a](https://github.com/CosmicFrontierLabs/rust-ephem/commit/bbfd76aa4a73075263b6e3376cbf0f6f437009b7))
* stray light constraint ([#224](https://github.com/CosmicFrontierLabs/rust-ephem/issues/224)) ([b40e7dc](https://github.com/CosmicFrontierLabs/rust-ephem/commit/b40e7dcb390d6921d441768dbe69b4974081877c))


### Bug Fixes

* datetime64 input, unit defaults, start-up cost and apparent-angle coverage ([#223](https://github.com/CosmicFrontierLabs/rust-ephem/issues/223)) ([7ffcc6f](https://github.com/CosmicFrontierLabs/rust-ephem/commit/7ffcc6fb25beb4d294708e07f45a1e4eadc8d24d))
* report the apparent Moon distance from MoonPhaseConstraint in grid, batch and single evaluation ([#233](https://github.com/CosmicFrontierLabs/rust-ephem/issues/233)) ([52b5984](https://github.com/CosmicFrontierLabs/rust-ephem/commit/52b598455e56fed3da19b97660d03ab87f05e8ff))


### Performance Improvements

* short-circuit expensive rules in masks, faster elementwise and get_body_pv; feat: from_arrays without velocities ([#228](https://github.com/CosmicFrontierLabs/rust-ephem/issues/228)) ([213eddd](https://github.com/CosmicFrontierLabs/rust-ephem/commit/213edddf24615240ad91574037cc64f194cfd282))

## [0.17.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.16.1...v0.17.0) (2026-11-18)


### Features

* add moon limb avoidance constraint ([#212](https://github.com/CosmicFrontierLabs/rust-ephem/issues/212)) ([0a902ba](https://github.com/CosmicFrontierLabs/rust-ephem/commit/0a902ba73b2043a955819336647df323c8335de8))
* apparent angles in constraint evaluation ([#218](https://github.com/CosmicFrontierLabs/rust-ephem/issues/218)) ([f4622d0](https://github.com/CosmicFrontierLabs/rust-ephem/commit/f4622d056742b187ad174959fb95287f5937fc32))
* build a FileEphemeris from in-memory arrays ([#215](https://github.com/CosmicFrontierLabs/rust-ephem/issues/215)) ([83a89c3](https://github.com/CosmicFrontierLabs/rust-ephem/commit/83a89c3ecc6f860334e4f505c7185502df6516e3))
* elementwise constraint evaluation ([#216](https://github.com/CosmicFrontierLabs/rust-ephem/issues/216)) ([e48ea42](https://github.com/CosmicFrontierLabs/rust-ephem/commit/e48ea42765154feaf85f1946b39e8d7950b6f351))
* **eop:** honour RUST_EPHEM_EOP_CACHE and RUST_EPHEM_EOP_CACHE_TTL ([#222](https://github.com/CosmicFrontierLabs/rust-ephem/issues/222)) ([e8f8a89](https://github.com/CosmicFrontierLabs/rust-ephem/commit/e8f8a89d03b46eb46381620130e6de9fea014f91))
* ephemeris positions and velocities at arbitrary times ([#214](https://github.com/CosmicFrontierLabs/rust-ephem/issues/214)) ([36f28c2](https://github.com/CosmicFrontierLabs/rust-ephem/commit/36f28c22dc233952abe82b67dbad57377911452e))


### Bug Fixes

* measure Earth limb angles from the limb and unify the Earth radius ([#213](https://github.com/CosmicFrontierLabs/rust-ephem/issues/213)) ([9455be6](https://github.com/CosmicFrontierLabs/rust-ephem/commit/9455be6cc43b55126fb1e7531ce6e41d03bfb236))

## [0.16.1](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.16.0...v0.16.1) (2026-11-01)


### Bug Fixes

* add missing unit test ([3955555](https://github.com/CosmicFrontierLabs/rust-ephem/commit/395555525a322b8567e44cdb1c1c16576c0521cd))
* add unit test ([3955555](https://github.com/CosmicFrontierLabs/rust-ephem/commit/395555525a322b8567e44cdb1c1c16576c0521cd))
* add unit test ([3955555](https://github.com/CosmicFrontierLabs/rust-ephem/commit/395555525a322b8567e44cdb1c1c16576c0521cd))
* fix for CI unit test failure ([3955555](https://github.com/CosmicFrontierLabs/rust-ephem/commit/395555525a322b8567e44cdb1c1c16576c0521cd))
* out of range crash fix ([3955555](https://github.com/CosmicFrontierLabs/rust-ephem/commit/395555525a322b8567e44cdb1c1c16576c0521cd))
* remove file ([3955555](https://github.com/CosmicFrontierLabs/rust-ephem/commit/395555525a322b8567e44cdb1c1c16576c0521cd))
* translate asteroid NAIF IDs for Horizons fallback ([#211](https://github.com/CosmicFrontierLabs/rust-ephem/issues/211)) ([c1c5168](https://github.com/CosmicFrontierLabs/rust-ephem/commit/c1c516885cbed0967abf5dcef40de895e7f24f70))


### Performance Improvements

* speed up constraint evaluation and free-roll attribution ([#209](https://github.com/CosmicFrontierLabs/rust-ephem/issues/209)) ([3955555](https://github.com/CosmicFrontierLabs/rust-ephem/commit/395555525a322b8567e44cdb1c1c16576c0521cd))

## [0.16.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.15.1...v0.16.0) (2026-10-30)


### Features

* add route_around method to constraints, for constraint avoidance ([#204](https://github.com/CosmicFrontierLabs/rust-ephem/issues/204)) ([c333355](https://github.com/CosmicFrontierLabs/rust-ephem/commit/c3333551d95cefa52afd173c0abc6fe5b771f397))
* add support for abberation correction for solar system bodies ([#206](https://github.com/CosmicFrontierLabs/rust-ephem/issues/206)) ([24e949b](https://github.com/CosmicFrontierLabs/rust-ephem/commit/24e949bebcdbf63e92a8c15b87742b453c7fa780))


### Bug Fixes

* evaluate constraints at fractional ephemeris times ([#208](https://github.com/CosmicFrontierLabs/rust-ephem/issues/208)) ([62aa62b](https://github.com/CosmicFrontierLabs/rust-ephem/commit/62aa62b9176b8e47dbdf5360d635951c6bb3aaf6))


### Performance Improvements

* Accelerate roll sweeps and moving body constraint evaluation ([#203](https://github.com/CosmicFrontierLabs/rust-ephem/issues/203)) ([02a49b3](https://github.com/CosmicFrontierLabs/rust-ephem/commit/02a49b3af42bff0054fdcab699955112e8dfb1f6))

## [0.15.1](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.15.0...v0.15.1) (2026-10-21)


### Bug Fixes

* correct GCRS/ITRS and TEME frame conversions ([#199](https://github.com/CosmicFrontierLabs/rust-ephem/issues/199)) ([4909090](https://github.com/CosmicFrontierLabs/rust-ephem/commit/49090900436d8e028d73072a13bf56f0f5cf5193))

## [0.15.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.14.2...v0.15.0) (2026-08-25)


### Features

* expose exact EOP2 data provenance ([#193](https://github.com/CosmicFrontierLabs/rust-ephem/issues/193)) ([a4a99d0](https://github.com/CosmicFrontierLabs/rust-ephem/commit/a4a99d0dda90dbbac8be0a90add24f0cd0316bbd))

## [0.14.2](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.14.1...v0.14.2) (2026-08-13)


### Bug Fixes

* code and documentation clean up for roll convention ([#191](https://github.com/CosmicFrontierLabs/rust-ephem/issues/191)) ([bef1f86](https://github.com/CosmicFrontierLabs/rust-ephem/commit/bef1f86fb097e61ba3c7a9cf9d1570d963cc7442))

## [0.14.1](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.14.0...v0.14.1) (2026-08-12)


### Bug Fixes

* coordinate roll range convention ([#189](https://github.com/CosmicFrontierLabs/rust-ephem/issues/189)) ([57f6f51](https://github.com/CosmicFrontierLabs/rust-ephem/commit/57f6f51997cc0122f2e5c270af419ff8f8d58872))

## [0.14.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.13.0...v0.14.0) (2026-08-10)


### Features

* record cause of visibility window start/end ([#184](https://github.com/CosmicFrontierLabs/rust-ephem/issues/184)) ([6e7a84e](https://github.com/CosmicFrontierLabs/rust-ephem/commit/6e7a84ea97587f5516f2a6748a3adb201ab727f0))


### Bug Fixes

* error on Sun out of ERFA valid time range ([#188](https://github.com/CosmicFrontierLabs/rust-ephem/issues/188)) ([c13761c](https://github.com/CosmicFrontierLabs/rust-ephem/commit/c13761cc3e6f96384e9e6162e8849db815c22903))
* update rust dependencies for security issue ([#186](https://github.com/CosmicFrontierLabs/rust-ephem/issues/186)) ([1269a9b](https://github.com/CosmicFrontierLabs/rust-ephem/commit/1269a9bf700190ed87527901dd79c37335e4563b))

## [0.13.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.12.0...v0.13.0) (2026-08-03)


### Features

* derive osculating elements from state vectors ([#180](https://github.com/CosmicFrontierLabs/rust-ephem/issues/180)) ([3f735ed](https://github.com/CosmicFrontierLabs/rust-ephem/commit/3f735ed57e454c38ed2080434e514d2d6fa4e9cc))


### Bug Fixes

* use WGS-72 for reference TLE propagation ([#181](https://github.com/CosmicFrontierLabs/rust-ephem/issues/181)) ([586eeff](https://github.com/CosmicFrontierLabs/rust-ephem/commit/586eeff98bdc343f09cdc7f9fd3814fce5373c78))

## [0.12.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.11.1...v0.12.0) (2026-07-23)


### Features

* record constraint values in output ([#177](https://github.com/CosmicFrontierLabs/rust-ephem/issues/177)) ([22bf0a1](https://github.com/CosmicFrontierLabs/rust-ephem/commit/22bf0a1af051d72e82e1348857dd5dd3ff04dac7))
* support for reading/writing constraints in a human readable TOML format ([#178](https://github.com/CosmicFrontierLabs/rust-ephem/issues/178)) ([d6db1b5](https://github.com/CosmicFrontierLabs/rust-ephem/commit/d6db1b5ce26cb364ac7cb0786b072427c35f6cd1))

## [0.11.1](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.11.0...v0.11.1) (2026-06-09)


### Bug Fixes

* add tle_record property to TLEEphemeris ([#174](https://github.com/CosmicFrontierLabs/rust-ephem/issues/174)) ([2b33727](https://github.com/CosmicFrontierLabs/rust-ephem/commit/2b33727da790d42843c63e822dfa441ccb687d58))

## [0.11.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.10.1...v0.11.0) (2026-06-07)


### Features

* add tle element helpers ([#173](https://github.com/CosmicFrontierLabs/rust-ephem/issues/173)) ([bd6147d](https://github.com/CosmicFrontierLabs/rust-ephem/commit/bd6147dc2a44490b5cfec742235fd0bdc62dcf95))
* **ephemeris:** add support for reading ephemeris from parquet files ([#169](https://github.com/CosmicFrontierLabs/rust-ephem/issues/169)) ([9ac6da3](https://github.com/CosmicFrontierLabs/rust-ephem/commit/9ac6da3adf6b4dfb40f49734ba56f210b3d44e27))


### Bug Fixes

* make fetching of current epoch tles use /gp endpoint ([#171](https://github.com/CosmicFrontierLabs/rust-ephem/issues/171)) ([eae5430](https://github.com/CosmicFrontierLabs/rust-ephem/commit/eae5430bbd8b3f1856516c9b47e9d83e2f7c4ce9))

## [0.10.1](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.10.0...v0.10.1) (2026-05-09)


### Bug Fixes

* **constraints:** Solar roll optimization ([#167](https://github.com/CosmicFrontierLabs/rust-ephem/issues/167)) ([6b731a7](https://github.com/CosmicFrontierLabs/rust-ephem/commit/6b731a7264717491f0c35a8e15688ce39e2220be))

## [0.10.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.9.2...v0.10.0) (2026-05-07)


### Features

* add new constraint that restricts roll to set range based on solar panel illumination ([#163](https://github.com/CosmicFrontierLabs/rust-ephem/issues/163)) ([c2b7951](https://github.com/CosmicFrontierLabs/rust-ephem/commit/c2b79518129be9f76d67031fad139b38c2e0ef7f))

## [0.9.2](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.9.1...v0.9.2) (2026-04-29)


### Bug Fixes

* roll_range support for atleast and xor constraints ([#161](https://github.com/CosmicFrontierLabs/rust-ephem/issues/161)) ([120e503](https://github.com/CosmicFrontierLabs/rust-ephem/commit/120e5038edee0049dff3b5eca8e062fbce99de7a))

## [0.9.1](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.9.0...v0.9.1) (2026-04-28)


### Bug Fixes

* allow use of FileEphemeris in constraint calculations ([#158](https://github.com/CosmicFrontierLabs/rust-ephem/issues/158)) ([9f44596](https://github.com/CosmicFrontierLabs/rust-ephem/commit/9f445962b16cc2b9ac7e83eb2d5cae6377d05f94))

## [0.9.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.8.0...v0.9.0) (2026-04-28)


### Features

* add FileEphemeris, which creates ephemeris object from file ([#156](https://github.com/CosmicFrontierLabs/rust-ephem/issues/156)) ([019823a](https://github.com/CosmicFrontierLabs/rust-ephem/commit/019823ad8010e348908c91abf42a5480eb6f7848))

## [0.8.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.7.0...v0.8.0) (2026-04-07)


### Features

* **constraints:** Add evaluate_batch and fix roll constraint calculation ([#152](https://github.com/CosmicFrontierLabs/rust-ephem/issues/152)) ([c380a61](https://github.com/CosmicFrontierLabs/rust-ephem/commit/c380a615a152129019485ffd9b08f7a9793053bd))

## [0.7.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.6.0...v0.7.0) (2026-03-30)


### Features

* **visibility:** field of regard / visibility should return sweep roll angles if target_roll is None ([#151](https://github.com/CosmicFrontierLabs/rust-ephem/issues/151)) ([157687a](https://github.com/CosmicFrontierLabs/rust-ephem/commit/157687a26f8d9290f3125cdea471038eebee14ae))


### Performance Improvements

* Field of regard optimizations ([#148](https://github.com/CosmicFrontierLabs/rust-ephem/issues/148)) ([e4800c9](https://github.com/CosmicFrontierLabs/rust-ephem/commit/e4800c919d6cbc2d5d923f4550c9c1e35df04d04))

## [0.6.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.5.2...v0.6.0) (2026-03-17)


### Features

* **constraints:** correctly handle roll angle for spacecraft ([#146](https://github.com/CosmicFrontierLabs/rust-ephem/issues/146)) ([7708df7](https://github.com/CosmicFrontierLabs/rust-ephem/commit/7708df7243c18e92c9e68326dca309709dd320df))

## [0.5.2](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.5.1...v0.5.2) (2026-03-15)


### Bug Fixes

* **refactor:** refactor pytest directory structure ([#112](https://github.com/CosmicFrontierLabs/rust-ephem/issues/112)) ([56e8980](https://github.com/CosmicFrontierLabs/rust-ephem/commit/56e898029612b94cd8c54802fcdec0231bc4f1b7))
* **types:** fix some typing issues ([#144](https://github.com/CosmicFrontierLabs/rust-ephem/issues/144)) ([128cbb4](https://github.com/CosmicFrontierLabs/rust-ephem/commit/128cbb4cec8fa19664177b4bca3148881129bd36))

## [0.5.1](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.5.0...v0.5.1) (2026-03-06)


### Bug Fixes

* constraint_wrapper.rs refactor ([#138](https://github.com/CosmicFrontierLabs/rust-ephem/issues/138)) ([74fb1e4](https://github.com/CosmicFrontierLabs/rust-ephem/commit/74fb1e4dc340775c54326b6bb1464013a4372b54))
* timeout when reading new TLE due to corrupted cache ([#140](https://github.com/CosmicFrontierLabs/rust-ephem/issues/140)) ([6901cf0](https://github.com/CosmicFrontierLabs/rust-ephem/commit/6901cf0c6ac2f5159c97f0a9d5f5d76799b527db))

## [0.5.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.4.0...v0.5.0) (2026-03-02)


### Features

* add constraint that is triggered if at least X sub constraints are violated ([#137](https://github.com/CosmicFrontierLabs/rust-ephem/issues/137)) ([00a4334](https://github.com/CosmicFrontierLabs/rust-ephem/commit/00a4334e96bd59624b254c24466eabf2f235fb75))
* add field or regard calculation ([#135](https://github.com/CosmicFrontierLabs/rust-ephem/issues/135)) ([4de1a17](https://github.com/CosmicFrontierLabs/rust-ephem/commit/4de1a176b7ebffeb926f641dd16b6220a6f67b0c))
* add support for adding boresight offsets to constraints ([#134](https://github.com/CosmicFrontierLabs/rust-ephem/issues/134)) ([2b34d49](https://github.com/CosmicFrontierLabs/rust-ephem/commit/2b34d499fffd11d31358087256efa85e2d3a061e))

## [0.4.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.3.2...v0.4.0) (2026-02-15)


### Features

* update on disk caching for Space-track TLEs ([#129](https://github.com/CosmicFrontierLabs/rust-ephem/issues/129)) ([1706c39](https://github.com/CosmicFrontierLabs/rust-ephem/commit/1706c39aeaddead0d904fddd70cb3662c7543c81))

## [0.3.2](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.3.1...v0.3.2) (2026-01-27)


### Bug Fixes

* Apply equation of equinoxes in TEME conversion ([#115](https://github.com/CosmicFrontierLabs/rust-ephem/issues/115)) ([faee2a5](https://github.com/CosmicFrontierLabs/rust-ephem/commit/faee2a53cf5848c48b5968087fbad7686e729fae))
* Fix eclipse penumbra geometry ([#113](https://github.com/CosmicFrontierLabs/rust-ephem/issues/113)) ([e670a50](https://github.com/CosmicFrontierLabs/rust-ephem/commit/e670a50b4f6ef48d23ad0f07fec9282325397355))
* Fix Horizons JDTDB conversion and interpolation ([#118](https://github.com/CosmicFrontierLabs/rust-ephem/issues/118)) ([d61a399](https://github.com/CosmicFrontierLabs/rust-ephem/commit/d61a399814b6a0bee4d84299a9a5b9d6532a3648))
* Fix MoonPhase constraint geometry ([#117](https://github.com/CosmicFrontierLabs/rust-ephem/issues/117)) ([3d1994b](https://github.com/CosmicFrontierLabs/rust-ephem/commit/3d1994b31d2d3a4e92a402b83bbb52e39ac74255))
* make fetch_tle error message clearer to user ([#122](https://github.com/CosmicFrontierLabs/rust-ephem/issues/122)) ([b22e515](https://github.com/CosmicFrontierLabs/rust-ephem/commit/b22e5151bac6e9f496a3c943601566466c9009a8))
* test failing in CI/CD ([#124](https://github.com/CosmicFrontierLabs/rust-ephem/issues/124)) ([4d8b054](https://github.com/CosmicFrontierLabs/rust-ephem/commit/4d8b054c1289d071dfdd6a4201815d697da9e78c))
* use observer-relative distances for angular radii ([#116](https://github.com/CosmicFrontierLabs/rust-ephem/issues/116)) ([b8089e5](https://github.com/CosmicFrontierLabs/rust-ephem/commit/b8089e55abe9d0c91dd86f0deabbe852aa346002))


### Performance Improvements

* cache results of get_timestamp_vec ([#125](https://github.com/CosmicFrontierLabs/rust-ephem/issues/125)) ([fa58fe4](https://github.com/CosmicFrontierLabs/rust-ephem/commit/fa58fe454a90fe64a63cde98e71f6620c0891960))

## [0.3.1](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.3.0...v0.3.1) (2026-01-14)


### Bug Fixes

* add more of this goodness ([6e761e4](https://github.com/CosmicFrontierLabs/rust-ephem/commit/6e761e40bd123055f4151fdc2f1f3f85ad344ab4))


### Performance Improvements

* add cosine opt to other constraints ([#110](https://github.com/CosmicFrontierLabs/rust-ephem/issues/110)) ([6c40a45](https://github.com/CosmicFrontierLabs/rust-ephem/commit/6c40a457f3e1d2f0925a9631a1a898a485b1daac))
* increase speed of airmass constraint calculation ([#111](https://github.com/CosmicFrontierLabs/rust-ephem/issues/111)) ([382edc1](https://github.com/CosmicFrontierLabs/rust-ephem/commit/382edc18307d5ec733a0afb273c489830b168da6))
* O(1) index lookup in in_constraint() ([d891d0b](https://github.com/CosmicFrontierLabs/rust-ephem/commit/d891d0b79f04ed180d62ebf106eeb02254e4e637))
* O(1) index lookup in in_constraint() instead of O(n) linear search ([820fc20](https://github.com/CosmicFrontierLabs/rust-ephem/commit/820fc20a56517a6134d901bc52b90880b0c0d2a2))
* remove redundant array clones in constraint macros ([#107](https://github.com/CosmicFrontierLabs/rust-ephem/issues/107)) ([bc18402](https://github.com/CosmicFrontierLabs/rust-ephem/commit/bc184020ae6ce1a0f648c315d3dc9b1ff26ddf67))
* use cosine threshold instead of acos in batch constraint evaluation ([365d206](https://github.com/CosmicFrontierLabs/rust-ephem/commit/365d20684e385724d1e5fb830af6fa5defc94668))
* use cosine threshold instead of acos in batch constraint evaluation ([b158a2c](https://github.com/CosmicFrontierLabs/rust-ephem/commit/b158a2c5eefac94463ab46ef1387f96ddd25477b))

## [0.3.0](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.2.1...v0.3.0) (2026-01-02)


### Features

* add sun/moon/earth ra/dec values in degrees and radians ([#105](https://github.com/CosmicFrontierLabs/rust-ephem/issues/105)) ([81bf0ae](https://github.com/CosmicFrontierLabs/rust-ephem/commit/81bf0aec788fc59929f6a018a311a0a2a6dd1075))


### Bug Fixes

* add dependabot for actions ([#97](https://github.com/CosmicFrontierLabs/rust-ephem/issues/97)) ([fd394c6](https://github.com/CosmicFrontierLabs/rust-ephem/commit/fd394c6f5be16187915ddf83ac1152a0c9c36f0a))
* fix image and changelog ([#104](https://github.com/CosmicFrontierLabs/rust-ephem/issues/104)) ([9ccff1b](https://github.com/CosmicFrontierLabs/rust-ephem/commit/9ccff1b050f4b7acab24ad674c32bcdcc2052ca1))

## [0.2.1](https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.2.0...v0.2.1) (2025-12-18)


### Bug Fixes

* don't include name of repo in tag ([#95](https://github.com/CosmicFrontierLabs/rust-ephem/issues/95)) ([ea24511](https://github.com/CosmicFrontierLabs/rust-ephem/commit/ea24511edac5b49f7969f88418e6208f57d33870))

[Changes][v0.2.1]


<a id="v0.2.0"></a>
## [v0.2.0: Add release-please](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.2.0) - 2025-12-18

### What's Changed
* Fix docs errors by [@jak574](https://github.com/jak574) in [#90](https://github.com/CosmicFrontierLabs/rust-ephem/pull/90)
* feat: add `release-please` versioning by [@jak574](https://github.com/jak574) in [#92](https://github.com/CosmicFrontierLabs/rust-ephem/pull/92)
* fix: use v in tag name by [@jak574](https://github.com/jak574) in [#94](https://github.com/CosmicFrontierLabs/rust-ephem/pull/94)
* chore(main): release rust_ephem 0.2.0 by [@jak574](https://github.com/jak574) in [#93](https://github.com/CosmicFrontierLabs/rust-ephem/pull/93)


**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.15...v0.2.0

[Changes][v0.2.0]


<a id="v0.1.15"></a>
## [v0.1.15: additional constraints and solar system body tracking](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.15) - 2025-12-11

### What's Changed
* Add more constraints by [@jak574](https://github.com/jak574) in [#87](https://github.com/CosmicFrontierLabs/rust-ephem/pull/87)
* Make `ConstraintResult` a Pydantic model by [@jak574](https://github.com/jak574) in [#88](https://github.com/CosmicFrontierLabs/rust-ephem/pull/88)
* Solar system body visibility by [@jak574](https://github.com/jak574) in [#89](https://github.com/CosmicFrontierLabs/rust-ephem/pull/89)


**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.14...v0.1.15

[Changes][v0.1.15]


<a id="v0.1.14"></a>
## [v0.1.14: Refactors and re-orgs](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.14) - 2025-12-07

### What's Changed
* Docs fixes by [@jak574](https://github.com/jak574) in [#69](https://github.com/CosmicFrontierLabs/rust-ephem/pull/69)
* Build(deps): Bump urllib3 from 2.5.0 to 2.6.0 by [@dependabot](https://github.com/dependabot)[bot] in [#71](https://github.com/CosmicFrontierLabs/rust-ephem/pull/71)
* Revamp of TLE handling by [@jak574](https://github.com/jak574) in [#73](https://github.com/CosmicFrontierLabs/rust-ephem/pull/73)
* Reduce boilerplate by [@jak574](https://github.com/jak574) in [#76](https://github.com/CosmicFrontierLabs/rust-ephem/pull/76)
* `hifitime` refactor by [@jak574](https://github.com/jak574) in [#70](https://github.com/CosmicFrontierLabs/rust-ephem/pull/70)
* Add API documentation for `fetch_tle()` by [@jak574](https://github.com/jak574) in [#79](https://github.com/CosmicFrontierLabs/rust-ephem/pull/79)
* Fix typing issue on `fetch_tle` `enforce_source` argument by [@jak574](https://github.com/jak574) in [#81](https://github.com/CosmicFrontierLabs/rust-ephem/pull/81)
* Reduce length and scope of README.md by [@jak574](https://github.com/jak574) in [#82](https://github.com/CosmicFrontierLabs/rust-ephem/pull/82)
* Add local multi platform build scripts by [@jak574](https://github.com/jak574) in [#75](https://github.com/CosmicFrontierLabs/rust-ephem/pull/75)
* Change tagline, get rid of broken `pre-commit` hook by [@jak574](https://github.com/jak574) in [#83](https://github.com/CosmicFrontierLabs/rust-ephem/pull/83)
* Remove deprecated `evaluate_batch` method. Allow in_constraint to take time arrays. by [@jak574](https://github.com/jak574) in [#85](https://github.com/CosmicFrontierLabs/rust-ephem/pull/85)

## New Contributors
* [@dependabot](https://github.com/dependabot)[bot] made their first contribution in [#71](https://github.com/CosmicFrontierLabs/rust-ephem/pull/71)

**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.13...v0.1.14

[Changes][v0.1.14]


<a id="v0.1.13"></a>
## [v0.1.13: Documentation updates, plus type fixes](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.13) - 2025-12-04

### What's Changed
* Read the Docs config plus Docs update by [@jak574](https://github.com/jak574) in [#63](https://github.com/CosmicFrontierLabs/rust-ephem/pull/63)
* Add missing requirements.txt for docs build by [@jak574](https://github.com/jak574) in [#64](https://github.com/CosmicFrontierLabs/rust-ephem/pull/64)
* More docs updates by [@jak574](https://github.com/jak574) in [#65](https://github.com/CosmicFrontierLabs/rust-ephem/pull/65)
* More docs updates by [@jak574](https://github.com/jak574) in [#66](https://github.com/CosmicFrontierLabs/rust-ephem/pull/66)
* fix(types): fix mismatched types in _rust_ephem.pyi by [@jak574](https://github.com/jak574) in [#68](https://github.com/CosmicFrontierLabs/rust-ephem/pull/68)


**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.12...v0.1.13

[Changes][v0.1.13]


<a id="v0.1.12"></a>
## [v0.1.12: Bug fix on type hint](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.12) - 2025-12-03

### What's Changed
* Fix `step_size` hinting by [@jak574](https://github.com/jak574) in [#62](https://github.com/CosmicFrontierLabs/rust-ephem/pull/62)


**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.11...v0.1.12

[Changes][v0.1.12]


<a id="v0.1.11"></a>
## [v0.1.11: Fix type hinting issues](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.11) - 2025-12-03

### What's Changed
* Fix type hinting issues by [@jak574](https://github.com/jak574) in [#61](https://github.com/CosmicFrontierLabs/rust-ephem/pull/61)


**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.10...v0.1.11

[Changes][v0.1.11]


<a id="v0.1.10"></a>
## [v0.1.10: Update to Typing Support](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.10) - 2025-12-01

### What's Changed
* Add generic `Ephemeris` type for type checking by [@jak574](https://github.com/jak574) in [#59](https://github.com/CosmicFrontierLabs/rust-ephem/pull/59)


**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.9...v0.1.10

[Changes][v0.1.10]


<a id="v0.1.9"></a>
## [v0.1.9: More optimizations and API name change](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.9) - 2025-11-26

### What's Changed
* Improve vectorization and update API naming scheme by [@jak574](https://github.com/jak574) in [#57](https://github.com/CosmicFrontierLabs/rust-ephem/pull/57)


**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.8...v0.1.9

[Changes][v0.1.9]


<a id="v0.1.8"></a>
## [v0.1.8: Vectorized constraint calculations](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.8) - 2025-11-26

### What's Changed
* Potential fix for code scanning alert no. 1: Workflow does not contain permissions by [@jak574](https://github.com/jak574) in [#54](https://github.com/CosmicFrontierLabs/rust-ephem/pull/54)
* Add vectorized constraint evaluation by [@jak574](https://github.com/jak574) in [#56](https://github.com/CosmicFrontierLabs/rust-ephem/pull/56)


**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.7...v0.1.8

[Changes][v0.1.8]


<a id="v0.1.7"></a>
## [v0.1.7: Reflect parameters back in Ephemeris objects](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.7) - 2025-11-21

### What's Changed
* Reflect Ephemeris Parameters back to user in objects by [@jak574](https://github.com/jak574) in [#53](https://github.com/CosmicFrontierLabs/rust-ephem/pull/53)


**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.6...v0.1.7

[Changes][v0.1.7]


<a id="v0.1.6"></a>
## [v0.1.6: Simplify TLE ingest](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.6) - 2025-11-21

### What's Changed
* Simplify TLE reading in TLEEphemeris with file, URL, and Celestrak support by [@Copilot](https://github.com/Copilot) in [#49](https://github.com/CosmicFrontierLabs/rust-ephem/pull/49)
* fix: missing entries in pyi files by [@jak574](https://github.com/jak574) in [#51](https://github.com/CosmicFrontierLabs/rust-ephem/pull/51)


**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.5...v0.1.6

[Changes][v0.1.6]


<a id="v0.1.5"></a>
## [v0.1.5: Add latitude / longitude / height values to Ephemeris](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.5) - 2025-11-20

### What's Changed
* Add latitude / longitude / height to all Ephemeris types by [@jak574](https://github.com/jak574) in [#46](https://github.com/CosmicFrontierLabs/rust-ephem/pull/46)


**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.4...v0.1.5

[Changes][v0.1.5]


<a id="v0.1.4"></a>
## [v0.1.4: Add OEM support](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.4) - 2025-11-18

### What's Changed
* bugfix: update types on Ephemeris properties by [@jak574](https://github.com/jak574) in [#38](https://github.com/CosmicFrontierLabs/rust-ephem/pull/38)
* feat: add support for CCDSD EOM files by [@jak574](https://github.com/jak574) in [#40](https://github.com/CosmicFrontierLabs/rust-ephem/pull/40)
* Add support for xor for constraints by [@jak574](https://github.com/jak574) in [#44](https://github.com/CosmicFrontierLabs/rust-ephem/pull/44)
* bugfix: add in missing OEMEphemeris definition in __init__.py by [@jak574](https://github.com/jak574) in [#42](https://github.com/CosmicFrontierLabs/rust-ephem/pull/42)


**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.3...v0.1.4

[Changes][v0.1.4]


<a id="v0.1.3"></a>
## [v0.1.3: Bug fix in constraint / visibility calculations](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.3) - 2025-11-17

### What's Changed
* feat: add index method to ephemeris by [@jak574](https://github.com/jak574) in [#29](https://github.com/CosmicFrontierLabs/rust-ephem/pull/29)
* Binary search for `index()` by [@jak574](https://github.com/jak574) in [#31](https://github.com/CosmicFrontierLabs/rust-ephem/pull/31)
* Don't let earth radius go to infinity by [@jak574](https://github.com/jak574) in [#33](https://github.com/CosmicFrontierLabs/rust-ephem/pull/33)
* bugfix: fix inverted constraints by [@jak574](https://github.com/jak574) in [#35](https://github.com/CosmicFrontierLabs/rust-ephem/pull/35)


**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.2...v0.1.3

[Changes][v0.1.3]


<a id="v0.1.2"></a>
## [v0.1.2: Fix versioning. Add  Earth/Sun/Moon angular size](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.2) - 2025-11-16

### What's Changed
* Add properties for Earth, Sun, Moon angular radii by [@jak574](https://github.com/jak574) in [#27](https://github.com/CosmicFrontierLabs/rust-ephem/pull/27)
* Fix version extraction from git tags in build workflow by [@Copilot](https://github.com/Copilot) in [#25](https://github.com/CosmicFrontierLabs/rust-ephem/pull/25)

## New Contributors
* [@Copilot](https://github.com/Copilot) made their first contribution in [#25](https://github.com/CosmicFrontierLabs/rust-ephem/pull/25)

**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.1...v0.1.2

[Changes][v0.1.2]


<a id="v0.1.1"></a>
## [v0.1.1: Refactors, optimizations, new methods, github CI](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.1) - 2025-11-16

### What's Changed
* feat: add pre-commit to repo by [@jak574](https://github.com/jak574) in [#5](https://github.com/CosmicFrontierLabs/rust-ephem/pull/5)
* feat: add github CI actions by [@jak574](https://github.com/jak574) in [#6](https://github.com/CosmicFrontierLabs/rust-ephem/pull/6)
* feat: add typing support to python package by [@jak574](https://github.com/jak574) in [#10](https://github.com/CosmicFrontierLabs/rust-ephem/pull/10)
* fix: fix issues with `ConstraintResult` `in_constraint` and `timestamp` by [@jak574](https://github.com/jak574) in [#8](https://github.com/CosmicFrontierLabs/rust-ephem/pull/8)
* Refactor code and directory structure by [@jak574](https://github.com/jak574) in [#12](https://github.com/CosmicFrontierLabs/rust-ephem/pull/12)
* Optimizations and improvements to calculating whether a target is constraint at a given time. by [@jak574](https://github.com/jak574) in [#14](https://github.com/CosmicFrontierLabs/rust-ephem/pull/14)
* Make `SkyCoord` generation lazy to make initial `Ephemeris` generation quicker. by [@jak574](https://github.com/jak574) in [#16](https://github.com/CosmicFrontierLabs/rust-ephem/pull/16)
* Put in place infrastructure to publish to PyPI by [@jak574](https://github.com/jak574) in [#18](https://github.com/CosmicFrontierLabs/rust-ephem/pull/18)
* More github action work by [@jak574](https://github.com/jak574) in [#19](https://github.com/CosmicFrontierLabs/rust-ephem/pull/19)
* More Actions Work by [@jak574](https://github.com/jak574) in [#20](https://github.com/CosmicFrontierLabs/rust-ephem/pull/20)
* More actions work...sigh by [@jak574](https://github.com/jak574) in [#21](https://github.com/CosmicFrontierLabs/rust-ephem/pull/21)
* Try maturin default build CI by [@jak574](https://github.com/jak574) in [#22](https://github.com/CosmicFrontierLabs/rust-ephem/pull/22)
* Final build CI updates.... by [@jak574](https://github.com/jak574) in [#23](https://github.com/CosmicFrontierLabs/rust-ephem/pull/23)


**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.0...v0.1.1

[Changes][v0.1.1]


<a id="v0.1.0"></a>
## [v0.1.0: First release](https://github.com/CosmicFrontierLabs/rust-ephem/releases/tag/v0.1.0) - 2025-11-14

### What's Changed
* release: commit v0.1.0 of rust-ephem by [@jak574](https://github.com/jak574) in [#2](https://github.com/CosmicFrontierLabs/rust-ephem/pull/2)

## New Contributors
* [@jak574](https://github.com/jak574) made their first contribution in [#2](https://github.com/CosmicFrontierLabs/rust-ephem/pull/2)

**Full Changelog**: https://github.com/CosmicFrontierLabs/rust-ephem/commits/v0.1.0

[Changes][v0.1.0]


[v0.2.1]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.2.0...v0.2.1
[v0.2.0]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.15...v0.2.0
[v0.1.15]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.14...v0.1.15
[v0.1.14]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.13...v0.1.14
[v0.1.13]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.12...v0.1.13
[v0.1.12]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.11...v0.1.12
[v0.1.11]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.10...v0.1.11
[v0.1.10]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.9...v0.1.10
[v0.1.9]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.8...v0.1.9
[v0.1.8]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.7...v0.1.8
[v0.1.7]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.6...v0.1.7
[v0.1.6]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.5...v0.1.6
[v0.1.5]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.4...v0.1.5
[v0.1.4]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.3...v0.1.4
[v0.1.3]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.2...v0.1.3
[v0.1.2]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.1...v0.1.2
[v0.1.1]: https://github.com/CosmicFrontierLabs/rust-ephem/compare/v0.1.0...v0.1.1
[v0.1.0]: https://github.com/CosmicFrontierLabs/rust-ephem/tree/v0.1.0

<!-- Generated by https://github.com/rhysd/changelog-from-release v3.9.1 -->

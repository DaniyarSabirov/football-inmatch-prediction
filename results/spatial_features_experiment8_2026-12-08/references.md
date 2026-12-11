# Literature references (experiment 8)

The status column says how far each entry was checked:

- **V**: bibliographic details (authors, title, venue, year) checked online on 2026-12-08 against
  the publisher, proceedings, arXiv or repository page listed.
- **S**: a standard reference; the details are given from well-established knowledge and were NOT
  re-checked online in this session.

No claim in this experiment depends on any result of these papers. They place the work in context
and credit the methods used.

| # | Reference | Used for | Status |
|---|---|---|---|
| 1 | Simpson, I., Beal, R. J., Locke, D., Norman, T. J. (2022). *Seq2Event: Learning the Language of Soccer Using Transformer-based Match Event Prediction.* Proc. 28th ACM SIGKDD (KDD '22), 3898–3908. eprints.soton.ac.uk/458099 | Prior next-event prediction from event sequences + context | V |
| 2 | Mendes-Neves, T., Meireles, L., Mendes-Moreira, J. (2024). *Forecasting Events in Soccer Matches Through Language.* arXiv:2402.06820 | Prior next-event forecasting (language-model view) | V |
| 3 | Decroos, T., Bransen, L., Van Haaren, J., Davis, J. (2019). *Actions Speak Louder than Goals: Valuing Player Actions in Soccer.* Proc. 25th ACM SIGKDD (KDD '19), Anchorage. arXiv:1802.07127 | Context: event-based models with location features (SPADL / VAEP) | V |
| 4 | Fernández, J., Bornn, L. (2018). *Wide Open Spaces: A statistical technique for measuring space creation in professional soccer.* MIT Sloan Sports Analytics Conference | Context: spatial value / space from tracking data (more than the visible-subset features used here) | V |
| 5 | StatsBomb (2021–). *StatsBomb 360 data* and the open-data specification (github.com/statsbomb/open-data). Euro 2020 release announcement: blogarchive.statsbomb.com | Data source: freeze frames (visible players only) and the `visible_area` polygon | V (existence and fields via the release notes and the mplsoccer documentation; spec PDF not opened) |
| 6 | Chen, T., Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* Proc. 22nd ACM SIGKDD, 785–794 | XGBoost | S |
| 7 | Lundberg, S. M., Erion, G., Chen, H., et al. (2020). *From local explanations to global understanding with explainable AI for trees.* Nature Machine Intelligence 2(1), 56–67. doi:10.1038/s42256-019-0138-9 | TreeSHAP (`pred_contribs`) | V |
| 8 | Fisher, A., Rudin, C., Dominici, F. (2019). *All Models are Wrong, but Many are Useful: Learning a Variable's Importance by Studying an Entire Class of Prediction Models Simultaneously.* JMLR 20(177), 1–81 | Permutation importance (model reliance) | S |
| 9 | Gneiting, T., Raftery, A. E. (2007). *Strictly Proper Scoring Rules, Prediction, and Estimation.* JASA 102(477), 359–378 | Log loss and Brier as proper scoring rules | S |
| 10 | Brier, G. W. (1950). *Verification of forecasts expressed in terms of probability.* Monthly Weather Review 78(1), 1–3 | Brier score | S |
| 11 | Kull, M., Perello-Nieto, M., Kängsepp, M., Silva Filho, T., Song, H., Flach, P. (2019). *Beyond temperature scaling: Obtaining well-calibrated multi-class probabilities with Dirichlet calibration.* NeurIPS 32, 12316–12326. arXiv:1910.12656 | Classwise ECE (with confidence ECE) | V |
| 12 | Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks.* ICML, PMLR 70, 1321–1330 | Top-label (confidence) ECE, reliability diagrams | S |
| 13 | Field, C. A., Welsh, A. H. (2007). *Bootstrapping clustered data.* JRSS B 69(3), 369–390. doi:10.1111/j.1467-9868.2007.00593.x | Cluster (match-level) bootstrap, and its consistency caveats | V |
| 14 | Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure.* Scandinavian Journal of Statistics 6(2), 65–70 | Holm adjustment of C1–C3 | S |
| 15 | Byrd, R. H., Lu, P., Nocedal, J., Zhu, C. (1995). *A Limited Memory Algorithm for Bound Constrained Optimization.* SIAM J. Sci. Comput. 16(5), 1190–1208 | L-BFGS-B (MLR solver) | S |
| 16 | Nocedal, J., Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer | Damped Newton with Armijo backtracking (MLR polish) | S |
| 17 | Andrew, A. M. (1979). *Another efficient algorithm for convex hulls in two dimensions.* Information Processing Letters 9(5), 216–219 | Monotone-chain convex hull | S |
| 18 | Sutherland, I. E., Hodgman, G. W. (1974). *Reentrant polygon clipping.* Communications of the ACM 17(1), 32–42 | Polygon clipping to the pitch | S |

Search sources used for the V entries: [Seq2Event (Southampton ePrints)](https://eprints.soton.ac.uk/458099/),
[Seq2Event pages (bibsonomy)](https://bibsonomy.org/bibtex/13563b041df53e73a279d017479c5b0d2),
[arXiv 2402.06820](https://arxiv.org/abs/2402.06820?context=cs), [arXiv 1802.07127](https://arxiv.org/abs/1802.07127v2),
[Sloan conference listing](https://sloansportsconference.com/research-papers/wide-open-spaces-a-statistical-technique-for-measuring-space-creation-in-professional-soccer),
[StatsBomb 360 Euro 2020 release](https://blogarchive.statsbomb.com/news/statsbomb-announce-the-release-of-free-statsbomb-360-data-euro-2020-available-now/),
[mplsoccer StatsBomb 360 example](https://mplsoccer.readthedocs.io/en/latest/gallery/pitch_plots/plot_sb360_frame.html),
[Lundberg et al. (PubMed)](https://pubmed.ncbi.nlm.nih.gov/32607472/),
[Kull et al. (NeurIPS proceedings)](https://proceedings.neurips.cc/paper/2019/hash/8ca01ea920679a0fe3728441494041b9-Abstract.html),
[Field & Welsh (RePEc)](https://ideas.repec.org/a/bla/jorssb/v69y2007i3p369-390.html).

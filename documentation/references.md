# References (IEEE style)

Each entry below was checked against the publisher or an indexing record (title, authors, venue,
volume, pages, year and DOI). Before final submission, open every DOI once more, because publisher
pages occasionally change.

[1] B. Saha and K. Goebel, "Battery Data Set," NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA, USA, 2007.

[2] B. Saha, K. Goebel, S. Poll, and J. Christophersen, "Prognostics methods for battery health monitoring using a Bayesian framework," *IEEE Trans. Instrum. Meas.*, vol. 58, no. 2, pp. 291–296, Feb. 2009, doi: 10.1109/TIM.2008.2005965.

[3] L. Lu, X. Han, J. Li, J. Hua, and M. Ouyang, "A review on the key issues for lithium-ion battery management in electric vehicles," *J. Power Sources*, vol. 226, pp. 272–288, 2013, doi: 10.1016/j.jpowsour.2012.10.060.

[4] W. Waag, C. Fleischer, and D. U. Sauer, "Critical review of the methods for monitoring of lithium-ion batteries in electric and hybrid vehicles," *J. Power Sources*, vol. 258, pp. 321–339, 2014, doi: 10.1016/j.jpowsour.2014.02.064.

[5] M. A. Hannan, M. S. H. Lipu, A. Hussain, and A. Mohamed, "A review of lithium-ion battery state of charge estimation and management system in electric vehicle applications: Challenges and recommendations," *Renew. Sustain. Energy Rev.*, vol. 78, pp. 834–854, 2017, doi: 10.1016/j.rser.2017.05.001.

[6] K. S. Ng, C.-S. Moo, Y.-P. Chen, and Y.-C. Hsieh, "Enhanced coulomb counting method for estimating state-of-charge and state-of-health of lithium-ion batteries," *Appl. Energy*, vol. 86, no. 9, pp. 1506–1511, 2009, doi: 10.1016/j.apenergy.2008.11.021.

[7] G. L. Plett, "Extended Kalman filtering for battery management systems of LiPB-based HEV battery packs: Part 1. Background," *J. Power Sources*, vol. 134, no. 2, pp. 252–261, 2004, doi: 10.1016/j.jpowsour.2004.02.031.

[8] X. Hu, S. Li, and H. Peng, "A comparative study of equivalent circuit models for Li-ion batteries," *J. Power Sources*, vol. 198, pp. 359–367, 2012, doi: 10.1016/j.jpowsour.2011.10.013.

[9] E. Chemali, P. J. Kollmeyer, M. Preindl, R. Ahmed, and A. Emadi, "Long short-term memory networks for accurate state-of-charge estimation of Li-ion batteries," *IEEE Trans. Ind. Electron.*, vol. 65, no. 8, pp. 6730–6739, Aug. 2018, doi: 10.1109/TIE.2017.2787586.

[10] M. Berecibar, I. Gandiaga, I. Villarreal, N. Omar, J. Van Mierlo, and P. Van den Bossche, "Critical review of state of health estimation methods of Li-ion batteries for real applications," *Renew. Sustain. Energy Rev.*, vol. 56, pp. 572–587, 2016, doi: 10.1016/j.rser.2015.11.042.

[11] K. A. Severson *et al.*, "Data-driven prediction of battery cycle life before capacity degradation," *Nature Energy*, vol. 4, no. 5, pp. 383–391, 2019, doi: 10.1038/s41560-019-0356-8.

[12] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.

[13] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min. (KDD '16)*, San Francisco, CA, USA, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.

[14] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.

[15] D. Bernardi, E. Pawlikowski, and J. Newman, "A general energy balance for battery systems," *J. Electrochem. Soc.*, vol. 132, no. 1, pp. 5–12, 1985, doi: 10.1149/1.2113792.

## Topic map

| Topic | References |
|---|---|
| Li-ion battery management in EVs | [3], [4], [5] |
| SOC estimation (review) | [4], [5] |
| SOH estimation | [6], [10], [11] |
| Coulomb counting | [6] |
| Extended Kalman filter | [7] |
| Equivalent circuit models | [8] |
| Machine learning for battery monitoring | [9], [11] |
| Random Forest regression | [12], [14] |
| XGBoost | [13] |
| Thermal modelling (heat generation) | [15] |
| Dataset | [1], [2] |

## Software references (cite in the Implementation chapter / appendix)

* Python Software Foundation, *Python Language*, https://www.python.org
* scikit-learn developers, *scikit-learn*, https://scikit-learn.org (see also [14])
* XGBoost developers, *XGBoost documentation*, https://xgboost.readthedocs.io (see also [13])
* Streamlit Inc., *Streamlit documentation*, https://docs.streamlit.io
* The pandas development team, *pandas*, https://pandas.pydata.org
* NumPy developers, *NumPy*, https://numpy.org
* Plotly Technologies Inc., *Plotly Python*, https://plotly.com/python
* SciPy developers, *SciPy* (`scipy.io.loadmat`, `PchipInterpolator`), https://scipy.org

The exact library versions used for the final run are stored in `models/*_config.json`.

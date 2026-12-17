# G2F (Genomes to Fields) maize GxE data: licence and citation

Checked 2026-12-17.

## Verdict

**Reuse and publication are allowed.** The dataset record is in the public domain under the **Open Data Commons Public
Domain Dedication and License (PDDL)**. No permission is needed and no non-commercial or share-alike condition applies.
The record asks that the dataset be cited by its DOI, and the CyVerse Data Commons user agreement asks the same. Cite it,
and also cite the data note that describes the release. No alternative dataset is needed.

## Evidence

### 1. Dataset landing page (authoritative)
URL: https://dc.cyverse.org/dataset/genomes_to_fields_2022_maize_genotype_by_environment_prediction_competition
(DOI 10.25739/tq5e-ak26 resolves here).

- Title: "Genomes to Fields 2022 Maize Genotype by Environment Prediction Competition"
- Author: "Genomes to Fields"; contributor "Dayane Cristina Lima"; publisher "CyVerse Data Commons"
- **License field: "Open Data Commons Public Domain Dedication and License (PDDL)"**, linked to
  http://www.opendefinition.org/licenses/odc-pddl. The page adds: "This dataset satisfies the Open Definition."
- **Citation field: "Genomes to Fields 2023. Genomes to Fields 2022 Maize Genotype by Environment Prediction Competition.
  CyVerse Data Commons. DOI 10.25739/tq5e-ak26"**
- Dates shown: publication "April 8, 2026, 06:53 (UTC)", last update "September 10, 2026, 18:02 (UTC)". These look like
  portal-migration dates, since the data note is from 2023. Cite the year in the citation field (2023).
- Usage: "By using the Data Commons you agree to the terms of our User Agreement".

### 2. CyVerse Data Commons User Agreement ("Updated December 3, 2021")
URL: https://cyverse.org/data-commons-user-agreement
- "The DC fully supports reuse of the data it hosts."
- Users must "follow the conditions that are stated in the data license for the dataset(s) you use." and "follow any
  conditions for data reuse stated in the associated metadata and ReadMe files."
- Users must "cite the dataset using its DOI or using the citation information available in the dataset landing page"
- "CyVerse Curated Data is required to have an ODC PDDL or CC0 license, unless prior arrangements are made"

### 3. Data note describing the release (BMC Research Notes, open access)
Lima DC, Washburn JD, Varela JI, Chen Q, Gage JL, Romay MC, Holland J, Ertl D, Lopez-Cruz M, Aguate FM, de los Campos G,
Kaeppler S, Beissinger T, Bohn M, Buckler E, Edwards J, Flint-Garcia S, Gore MA, Hirsch CN, Knoll JE, McKay J, Minyo R,
Murray SC, Ortez OA, Schnable JC, Sekhon RS, Singh MP, Sparks EE, Thompson A, Tuinstra M, Wallace J, Weldekidan T, Xu W,
de Leon N (2023). Genomes to Fields 2022 Maize genotype by Environment Prediction Competition. *BMC Research Notes* 16:148.
https://doi.org/10.1186/s13104-023-06421-z (PMC10353085).
- "The data described in this Data note can be freely and openly accessed on CyVerse under 10.25739/tq5e-ak26."
- The article is CC BY 4.0 ("This article is licensed under a Creative Commons Attribution 4.0 International License.").
  The page also applies the CC0 1.0 waiver to the data it contains, "unless otherwise stated in a credit line to the data."
- The project is collaborative and "all the data generated becomes publicly available."
- Weather files come from NASA POWER and are subject to that source's terms. **We use no weather file in the primary
  analysis.** If the environmental-covariate baseline of PREREG_v4 (W2-a, arm `ec_ridge`) uses files 4_/6_, cite NASA POWER
  as well.

### 4. Release readme and COMPETITION_DATA_README.docx (both checked 2026-12-17)
- `readme.txt` (copy in `strengthen/ext/g2f/readme.txt` and `strengthen/ext/g2f_geno/readme.txt`, identical content): states no
  licence and gives a contact: "please contact g2f@wisc.edu".
- **`COMPETITION_DATA_README.docx`** (downloaded 2026-12-17 from
  `https://data.cyverse.org/dav-anon/iplant/projects/commons_repo/curated/GenomesToFields_GenotypeByEnvironment_PredictionCompetition_2023/COMPETITION_DATA_README.docx`,
  SHA-256 9fd0ce33...b736; read in full, text extracted with `python3 -I`). **It contains no licence, no terms of use and no
  restriction on reuse or publication.** Its only conditions-like statements are: "All data is provided as is!", that the data
  are curated and lightly filtered with errors left in, and that the genotype file "is minimally filtered. Please perform your
  own quality control before using it." It points to the competition web site (www.maizegxeprediction2022.org, for competition
  rules; unreachable from this environment on 2026-12-17, proxy 502) and to a Google Drive folder used during the competition.
  Competition rules govern the 2022-23 competition, not the later public DOI release. **Conclusion: nothing stricter than PDDL;
  the open item from v4 is closed.** The weather file remains subject to NASA POWER terms (not used); the EC file is from an
  unpublished APSIM model by Aguate et al. (cite as the readme names it if the EC arms are reported).
- The docx documents the genotype provenance that must be cited if genomic features are used: Practical Haplotype Graph
  imputation (Bradbury et al. 2022, Bioinformatics 38:3698-702), hybrid genotypes built with TASSEL 5
  (Bradbury et al. 2007, Bioinformatics 23:2633-2635), positions of the 600k array (Unterseer et al. 2014, BMC Genomics 15:823),
  B73 v5 (Hufford et al. 2021, Science 373:655-662). Raw reads: BioProjects PRJNA385022, SRP021921, SRP009896, SRP004282,
  PRJNA530187.

### 5. G2F website
https://www.genomes2fields.org/resources/ lists releases under "Release to Public (DOI)". It gives no separate licence
or terms of use.

## Text for the paper

Data availability (draft):
> The maize field-trial data are the Genomes to Fields 2022 Maize Genotype by Environment Prediction Competition release
> (Genomes to Fields 2023; CyVerse Data Commons, https://doi.org/10.25739/tq5e-ak26; Lima et al. 2023), released under the
> Open Data Commons Public Domain Dedication and License. We used the training trait file (2014-2021). The simulator data are
> generated by the code in the repository [URL, archived DOI], which also contains the scripts that download and
> preprocess the G2F file.

References to add:
1. Genomes to Fields (2023). Genomes to Fields 2022 Maize Genotype by Environment Prediction Competition. CyVerse Data
   Commons. https://doi.org/10.25739/tq5e-ak26
2. Lima DC et al. (2023), BMC Research Notes 16:148, https://doi.org/10.1186/s13104-023-06421-z (full author list above).
3. If the environmental covariates are used: NASA POWER (https://power.larc.nasa.gov/), per its citation guidance.

Acknowledgement (courtesy, not required):
> We thank the Genomes to Fields Initiative and its collaborators for making the data public.

## Do not redistribute the raw files in the repository

PDDL allows redistribution. Still, keep `strengthen/ext/` out of git (it is already ignored) and ship a download script with
the file checksum instead. This keeps the repository small and points users to the DOI of record.

## Other data examined (from PLAN.md, unchanged)
- MIT pushing dataset: CC BY-NC-SA, but structurally unusable (no disturbance shared across actions).
- Omnipush: CC BY 4.0, but offline.

## v5 addition: genotype data (downloaded 2026-12-17 for the genomic-feature go/no-go)

Source: the same DOI record (10.25739/tq5e-ak26, PDDL), CyVerse Data Store anonymous WebDAV,
`https://data.cyverse.org/dav-anon/iplant/projects/commons_repo/curated/GenomesToFields_GenotypeByEnvironment_PredictionCompetition_2023/Training_data/`
(the landing page links `.../iplant/home/shared/commons_repo/...`, which redirects there). Stored in `strengthen/ext/g2f_geno/`
(gitignored, untrusted, parsed only with `python3 -I`):

| file | size | SHA-256 |
|---|---|---|
| 5_Genotype_Data_All_Years.vcf.zip (VCF 4.0, 4 928 hybrids x 437 214 variants, 8.6 GB uncompressed; never unzipped to disk) | 368 MB | 570a5bb0f5aac301eafbb159a6f4ff90cf27dd1b171229733a965a32284c1e24 |
| 1_Training_Trait_Data_2014_2021.csv (identical to `ext/g2f/trait.csv`) | 25 MB | 5fd2bfc48434555081401bbf2b2a9a0417d1b16e75560763d634df5e9c5637fd |
| 2_Training_Meta_Data_2014_2021.csv | 78 KB | 229dec2cec4f132e798b86e7a730c35bbd6af8dd6dc52460aa57239ce645b803 |
| All_hybrid_names_info.csv | 272 KB | e0a2b012b0233470ee528f3f34db250ea96925fdf29c7fb53e69b78a272d3f6a |
| GenoDataSources.txt | 209 KB | 2d54b30f5c8fbf39faf8261ef914021ca5c0f1d7f89ba4af957337f5f7845c66 |
| GenoDataSourcesWithUpdatedBioProject.txt | 164 KB | 26f81ae1e7a959b9d68baec6c73223a485a6c003264e6ddeab1305a6ee15c238 |
| COMPETITION_DATA_README.docx | 37 KB | 9fd0ce330f77e841b0ba36d9c99a986a0ec67dacfe0204eb5b4d30a1ea28b736 |
| readme.txt | 4 KB | b7431cc2f5f74d323011413f1588d8ec2cb9a1343d10c525363928fe67ecbe16 |

Derived (gitignored): `geno_thin20.npz` (every 20th variant, int8 dosage; `scripts/g2f_geno_thin.py`), `hybrid_pcs_v5.csv`
(first 10 genotype PCs of the 4 423 genotyped trait-file hybrids; `scripts/g2f_core_v5.hybrid_pcs`). Licence: PDDL, as the record.
Weather, soil and EC files were not downloaded for v5: they do not vary across hybrids within an environment, so they cannot be
action features (they could only enter as context, which the v4.2 EC arms already do).

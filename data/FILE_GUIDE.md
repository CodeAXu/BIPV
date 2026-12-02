# Workbook guide

Filenames and text use English; worksheet structure is preserved. The following descriptions identify
contents; they do not add or replace scientific definitions in the supplied tables.

| Workbook | Contents | Entry sheets |
| --- | --- | --- |
| `city_generation.xlsx` | City rooftop and facade areas and generation, identifiers and correction records | `Generation_Corrected`, `Correction_Log` |
| `ghsl_city_context.xlsx` | Urban morphology, GHSL matching information and derived city features | `GHSL_Raw_Urban_Morphology`, `Derived_City_Features` |
| `city_income.xlsx` | Income classifications and their alignment to city records | `City_Income_Aligned`, `Alignment_Log` |
| `residential_tariffs.xlsx` | Residential electricity tariff inputs and recorded sources/alignment | `Electricity_Prices_Aligned`, `Alignment_Log` |
| `bipv_costs.xlsx` | Ordinary PV and BIPV cost inputs, scenario values and recorded sources | `BIPV_Prices_Aligned`, `Alignment_Log` |
| `bipv_loss_parameters.xlsx` | Financing, loss, lifetime and LCOE assumptions and formula templates | `Assumptions_Main`, `WACC_by_Income`, `Loss_Timeline_30yr`, `LCOE_Template`, `Sources` |
| `grid_emission_factors.xlsx` | City/country electricity emission factors and associated carbon input records | `City_Carbon_Data`, `Country_EF_Latest`, `Sources_Assumptions` |
| `carbon_prices.xlsx` | Carbon price assumptions and city carbon-value records | `City_Carbon_Value`, `Assumptions` |
| `bipv_lcoe_results.xlsx` | City economic calculations in long/wide scenario layouts | `LCOE_Long`, `LCOE_Wide`, `Assumptions` |
| `bipv_lcoe_with_carbon.xlsx` | City LCOE/economic records and associated carbon-benefit calculations | `LCOE_Long`, `LCOE_Wide`, `Carbon_Benefits` |
| `bipv_carbon_benefits_and_savings.xlsx` | Carbon benefits and monetary savings records | `Carbon_Benefits`, `Assumptions` |
| `bipv_rooftop_returns.xlsx` | Rooftop-only economic results, income/continent summaries | `Roof_Only_LCOE_Long`, `Base_Rooftop_Result`, `Income_Summary`, `Continent_Summary` |
| `bipv_rooftop_classes_and_facade.xlsx` | City classifications and facade-addition requirements/subsets | `Base_City_Classes_Revised`, `Group2_Facade_Requirements`, `Calculation_Notes` |
| `bipv_facade_expansion_carbon.xlsx` | Facade-addition generation and carbon results, with state summaries | `Group2_Added_Facade_Carbon`, `Substate_Summary`, `Calculation_Notes` |
| `bipv_local_rooftop_opportunities.xlsx` | City-level local rooftop opportunity summaries and classification subsets | `City_Summary` and associated subset sheets |
| `local_rooftop_grid_samples.xlsx` | Retained city summaries, sampled local grids and small-area exclusions | `Filtered_Cities`, `Grid_Samples`, `Removed_Small_Area_Cities` |

`metadata/columns.csv` supplies exact column labels and positions for all worksheets.
For fields whose meaning is not explicit in the source headers or explanatory
sheets, a definition requires the originating calculation code; none is invented
in this guide. Preserve compound geographical identity when combining tables.

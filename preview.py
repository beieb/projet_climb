import pandas as pd
import matplotlib.pyplot as plt
import numpy as np 
import seaborn as sns
import sklearn as sk
import pickle as pkl
from climber_extractor import ExtractClimber as ec
import os 
from sklearn.preprocessing import StandardScaler


class preview:
    #file_info = './climber_result/athlete_information.csv'
    #file_results = './climber_result/athlete_results.csv'
    file_climber = './climber/climber_df.csv'
    file_routes_rated = './climber/routes_rated.csv'
    file_grades_conversion = './climber/grades_conversion_table.csv'
    def load_and_preview(path):
        # Load CSV file into a DataFrame
        data = pd.read_csv(path)
        return data
    def analyze_missing_value(df, name):
        # Analyze and print missing values information
        missing_values = df.isnull().sum()
        print ("Missing values per column:\n", missing_values)
        total_cells = df.size
        total_missing = missing_values.sum()
        print("Total missing values:", total_missing)
        print("Percentage of missing values:", (total_missing / total_cells) * 100)
        preview.show_as_graph(missing_values, './fig/missing_value/missing_value'+name+'.png') 
    
    def show_as_graph(missing_values,path):
        # Visualize missing values as a bar chart
        plt.figure(figsize=(10, 6))
        missing_values.plot(kind='bar')
        plt.title('Missing Values per Column')
        plt.xlabel('Columns')
        plt.ylabel('Number of Missing Values')
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        #plt.show() 

    def show_as_courbe(df, path, x_col, y_col):

        # Conversion automatique en datetime si besoin
        if x_col in df.columns:
            if "date" in x_col.lower():
                df[x_col] = pd.to_datetime(df[x_col], errors="ignore")

        # Trier pour un affichage propre
        df_sorted = df.sort_values(x_col)
        print(df_sorted.head())
        plt.figure(figsize=(12, 6))

        # --- Nuage de points ---
        plt.scatter(
            df_sorted[x_col], 
            df_sorted[y_col], 
            s=20, 
            alpha=0.5, 
            label=f"{y_col} individuels"
        )

        # --- Courbe de la moyenne par X ---
        df_mean = df_sorted.groupby(x_col)[y_col].mean().reset_index()

        plt.plot(
            df_mean[x_col], 
            df_mean[y_col], 
            linewidth=2, 
            color='red', 
            label=f"Moyenne de {y_col} par {x_col}"
        )

        # Labels
        plt.title(f"{y_col} par rapport à {x_col}")
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        plt.xticks(rotation=45)
        plt.legend()
        plt.tight_layout()

        plt.savefig(path)
        plt.close()

    def get_athlete_info(df, athlete_id,col):
        row = df[df["user_id"] == athlete_id]

        if row.empty:
            raise ValueError(f"Aucun athlète trouvé : {athlete_id}")

        col_content = str(row.iloc[0][col]).strip().lower()

        return col_content
    

    def analyze_distributions(df, fig_name, transparent):
        """
        Visualise la distribution de chaque variable numérique
        """
        # Statistiques descriptives
        print('Statistiques descriptives')
        pd.set_option('display.max_columns', None)
        print(df.describe())
        # Visualisation des distributions
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        n_cols = len(numeric_cols)
        
        fig, axes = plt.subplots(n_cols, 2, figsize=(15, 5*n_cols))
        for i, col in enumerate(numeric_cols):
            # Histogramme
            sns.histplot(data=df, x=col, ax=axes[i,0])
            axes[i,0].set_title(f'Distribution de {col}')
            
            # Boxplot
            sns.boxplot(data=df, y=col, ax=axes[i,1])
            axes[i,1].set_title(f'Boxplot de {col}')
        
        plt.tight_layout()
        plt.savefig(fig_name, dpi=100, transparent=transparent)
        print(f'Fichier {fig_name} enregistré.')


    def advanced_visualization(df, target_col, fig_name, transparent):
        plt.figure(figsize=(10, 6))
        sns.histplot(data=df, x=target_col, kde=True, color='blue', bins=30)
        plt.title(f'Distribution of {target_col}')
        plt.xlabel(target_col)
        plt.ylabel('Frequency')
        plt.tight_layout()
        plt.savefig(fig_name, transparent=transparent)
        plt.close()
    
    def standard_scaling(df):
        scaler = StandardScaler()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.drop("grade_class")
        df_scaled = df.copy()
        df_scaled[numeric_cols] = scaler.fit_transform(df[numeric_cols])
        print("Normalisation des données")
        print("\n"+bold('Aperçu des données après scaling :'))
        print(df.head(10))
        print("\n"+bold('Statistiques descriptives :'))
        print(df_scaled.describe())
        return scaler, df_scaled

    def save_data_and_parameters(df, data_file, scaler, param_file):
        df.to_csv(data_file, index=False)
        num_cols = df.select_dtypes(include=[np.number]).columns
        dic = {'mean': scaler.mean_,
                'scale': scaler.scale_,
                'outlier_bounds': {col : { "lower" : df[col] .quantile(0.25) - 1.5 * (df[col].quantile(0.75) - df[col].quantile(0.25)),
                                          "upper" : df[col] .quantile(0.75) + 1.5 * (df[col].quantile(0.75) - df[col].quantile(0.25))}
                                            for col in num_cols}}
        with open(param_file, 'wb') as f:
            pkl.dump(dic, f)
    
    def analyze_correlations(df, bound):
        """
        Calcule et visualise la matrice de corrélation
        """
        # Calcul de la matrice de corrélation
        corr_matrix = df.corr()
        # Visualisation
        plt.figure(figsize=(12, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
        plt.title('Matrice de corrélation')
        plt.tight_layout()
        plt.savefig('corr.png', dpi=100, transparent=False)
        plt.show()
        # Affichage
        print("Matrice des corrélations")
        print(corr_matrix)
        # Identification des fortes corrélations
        print("\n" + bold(f'Corrélations supérieures à {bound} :') )
        fortes_correlations = np.where(np.abs(corr_matrix) >= bound)    
        for i, j in zip(*fortes_correlations):
            if i != j and i < j:  # Évite la diagonale et les doublons
                print(f"{corr_matrix.index[i]} et {corr_matrix.columns[j]} : {corr_matrix.iloc[i, j]:.2f}")

    def analyze_class_balance(df, target_col):
        """
        Analyse et visualise la distribution des classes
        """
        print('Analyse de la variable de sortie : ' + target_col)
        # Distribution des classes
        class_distribution = df[target_col].value_counts()
        class_distribution = class_distribution.sort_index()
        print(bold("Distribution des classes :"))
        print(class_distribution)

        # Calcul du ratio
        ratio = class_distribution.max() / class_distribution.min()
        print("\n" + bold('Ratio classe majoritaire/minoritaire : ') + f'{ratio:.2f}')

        # Visualisation
        plt.figure(figsize=(8, 6))
        sns.countplot(data=df, x=target_col)
        plt.title('Distribution des classes')
        plt.savefig('balance.png', dpi=100, transparent=False)
        plt.show()


class correction: 
    def stock_missing_value(df):
        # Stock missing values in a separate DataFrame
        df_na = df[df.isna().any(axis=1)]
        return df_na
    
    def suppr_missing_value(df):
    # Suppress rows with missing values
        df.dropna(inplace=True)
        return df
    
    def impute_missing_value_raisonnable(df, col_name):
        # Impute missing values with mean of the column
        # Convertir en numérique (valeurs invalides → NaN)
        df[col_name] = pd.to_numeric(df[col_name], errors="coerce")

        # Calculer la moyenne (en ignorant les NaN)
        mean_age = df[col_name].mean()

        # Remplacer les NaN par la moyenne
        df[col_name] = df[col_name].fillna(mean_age)

        # Facultatif : convertir en entier
        return df
    
    def modification_file(df, col_name, new_value):
        df[col_name] = df[col_name].fillna(new_value)
        return df
    
    def extract_result(df_results,cat, climber_id):
        # Extract results for a specific climber by their ID
        climber_results = df_results[df_results[cat] == climber_id].copy()
        return climber_results
    
    
    
    '''def Standardisation(df):
        scaler = StandardScaler()
        df_scaled = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)
        return df_scaled'''
    

class analysis:
    def analyze_correlation(df):
        corr = df.corr()
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm')
        plt.title('Correlation Matrix')
        plt.tight_layout()
        plt.savefig('./fig/correlation_matrix.png')
        #plt.show()
class ansi_esc:
    PURPLE = "\033[95m"
    CYAN = "\033[96m"
    DARKCYAN = "\033[36m"
    BLUE = "\033[94m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
    END = "\033[0m"

def bold(s):
	return ansi_esc.BOLD + str(s) + ansi_esc.END 

def green(s):
	return ansi_esc.GREEN + str(s) + ansi_esc.END 

def cyan(s):
	return ansi_esc.CYAN + str(s) + ansi_esc.END 





'''df_climber = preview.load_and_preview(preview.file_climber)

df_climber = df_climber.drop(columns=['grades_mean'])
df_climber.to_csv('./climber/climber_df.csv', index=False)


preview.analyze_missing_value(df_climber, '_climber_before_correction')
df_routes_rated = preview.load_and_preview(preview.file_routes_rated)
preview.analyze_missing_value(df_routes_rated, '_routes_rated_before_correction')
df_grades_conversion = preview.load_and_preview(preview.file_grades_conversion)
preview.analyze_missing_value(df_grades_conversion, '_grades_conversion_before_correction')
'''
import pandas as pd

df_users = pd.read_csv('./climber/climber_df.csv')
df_climbs = pd.read_csv('./climber/climber_nameID.csv')   # user_id, grade_mean, name_id
df_routes = pd.read_csv('./climber/routes_rated.csv')

# Merge ascensions ↔ users
df_merged = df_climbs.merge(
    df_users,
    on="user_id",
    how="left"
)

# Merge routes
df_merged = df_merged.merge(
    df_routes,
    on="name_id",
    how="left"
)

print(df_merged.columns)

# ✅ CALCUL DU GRADE MAX (CORRECT)
grade_max_per_user = (
    df_merged
    .groupby("user_id")["grade_mean_x"]
    .max()
    .reset_index(name="grade_max")
)

# Ajout à la table grimpeurs
df_users = df_users.merge(
    grade_max_per_user,
    on="user_id",
    how="left"
)

# ❌ Suppression des colonnes qui causent la fuite
cols_to_drop = [
    'grades_mean',
    'grades_last',
    'grades_first',
    'grades_mean_x',
    'grades_mean_y',
    'grade_max'
]

scaler, df_climber_scaled = preview.standard_scaling(df_users)

df_climber_scaled.to_csv('./climber/NormClimber1.csv', index=False)

df_users = df_users.drop(columns=[c for c in cols_to_drop if c in df_users.columns])

# Export final

scaler, df_climber_scaled = preview.standard_scaling(df_users)
df_climber_scaled.to_csv('./climber/NormClimber2.csv', index=False)

#df_climber = df_climber.drop(columns=['country','date_first','date_last'])
preview.save_data_and_parameters(df_climber_scaled, './climber/climber_df_standardized.csv', scaler, './climber/climber_df_scaler.pkl')
#preview.analyze_correlations(df_climber, 0.5)
#preview.analyze_class_balance(df_climber,'grades_max')



'''df_climber['grade_class'] = pd.cut(
    df_climber['grades_max'],
    bins=[28,34,40,46,52,58,77],
    labels=[0,1,2,3,4,5]
)
df_climber["grade_class"] = df_climber["grade_class"].astype(int)
df_climber = df_climber.drop(columns=['country','date_first','date_last'])
df_climber.to_csv('./climber/climber_df.csv', index=False)

#preview.advanced_visualization(df_climber, 'height', './fig/climber/height_distribution.png', False)
#preview.advanced_visualization(df_climber, 'weight', './fig/climber/weight_distribution.png', False)
#preview.advanced_visualization(df_climber, 'age', './fig/climber/age_distribution.png', False)
preview.analyze_distributions(df_climber, './fig/climber/climber_distributions.png', False)
scaler, df_climber_scaled = preview.standard_scaling(df_climber)
#df_climber = df_climber.drop(columns=['country','date_first','date_last'])
preview.save_data_and_parameters(df_climber_scaled, './climber/climber_df_standardized.csv', scaler, './climber/climber_df_scaler.pkl')
#preview.analyze_correlations(df_climber, 0.5)
#preview.analyze_class_balance(df_climber,'grades_max')
'''





'''
df_climb_info = preview.load_and_preview(preview.file_info)
preview.analyze_missing_value(df_climb_info, '_climber_before_correction')
df_climb_result = preview.load_and_preview(preview.file_results)
preview.analyze_missing_value(df_climb_result, '_result_before_correction')
#correction.impute_missing_value_raisonnable(df_climb_info, 'arm_span')
#correction.impute_missing_value_raisonnable(df_climb_info, 'height')
correction.suppr_missing_value(df_climb_info)
correction.modification_file(df_climb_info, 'paraclimbing_sport_class', "no")
preview.analyze_missing_value(df_climb_info, '_climber_info_after_suppression')

df_suppr_missing=correction.stock_missing_value(df_climb_info)
id_supprimes = df_suppr_missing["athlete_id"].unique()
df_climb_result_filterd = df_climb_result[~df_climb_result["athlete_id"].isin(id_supprimes)]
df_merged = pd.merge(df_climb_result_filterd, df_climb_info, on='athlete_id', how='inner')
df_merged['age-at-event'] = (pd.to_datetime(df_merged['date']) - pd.to_datetime(df_merged['birthday'])).dt.days // 365
df_merged['apeIndex'] = (df_merged['arm_span'] / df_merged['height'])
#df_climber_infoResult = df_merged[['athlete_id','event_id', 'age-at-event','rank','gender','paraclimbing_sport_class', 'discipline', 'arm_span', 'height']]
df_climber_infoResult = df_merged[['athlete_id','event_id', 'age-at-event','rank', 'arm_span', 'height', 'apeIndex']]
df_climber_infoResult = df_climber_infoResult[df_climber_infoResult['rank'] < 999]
df_climber_infoResult = df_climber_infoResult[df_climber_infoResult['age-at-event'] >=5]
#df_climber_infoResult = df_climber_infoResult[df_climber_infoResult['height'] >=25]
df_climber_infoResult = df_climber_infoResult[df_climber_infoResult['height'] >=1]

df_climber_infoResult.to_csv("./climber_result/age_at_event.csv", index=False)
preview.show_as_courbe(df_climber_infoResult, './fig/rank_at_age_gen.png', 'rank', 'apeIndex') 


df_age = preview.load_and_preview('./climber_result/age_at_event.csv')
preview.show_as_courbe(df_age, './fig/age_at_event/age_at_event_overall.png', 'age-at-event', 'rank')
preview.advanced_visualization(df_age, 'age-at-event', './fig/age_at_event/age_distribution.png', False)
preview.advanced_visualization(df_age, 'rank', './fig/age_at_event/rank_distribution.png', False)
scaler, df = preview.standard_scaling(df_age)
preview.save_data_and_parameters(df, './climber_result/age_at_event_standardized.csv', scaler, './climber_result/age_at_event_scaler.pkl')
df_test = preview.load_and_preview('./climber_result/age_at_event_standardized.csv')
preview.advanced_visualization(df_test, 'age-at-event', './fig/age_at_event/age_distribution_standardized.png', False)

df_climb_info = preview.load_and_preview(preview.file_info)
preview.analyze_missing_value(df_climb_info, '_climber_before_correction')
df_climb_result = preview.load_and_preview(preview.file_results)
preview.analyze_missing_value(df_climb_result, '_result_before_correction')
#correction.impute_missing_value_raisonnable(df_climb_info, 'arm_span')
#correction.impute_missing_value_raisonnable(df_climb_info, 'height')
correction.modification_file(df_climb_info, 'paraclimbing_sport_class', "no")
preview.analyze_missing_value(df_climb_info, '_climber_info_after_suppression')
df_suppr_missing=correction.stock_missing_value(df_climb_info)
id_supprimes = df_suppr_missing["athlete_id"].unique()
df_climb_result_filterd = df_climb_result[~df_climb_result["athlete_id"].isin(id_supprimes)]
correction.suppr_missing_value(df_climb_info)
preview.analyze_missing_value(df_climb_result, '_climber_after_suppression')
df_merged = pd.merge(df_climb_result_filterd, df_climb_info, on='athlete_id', how='inner')
df_merged['age-at-event'] = (pd.to_datetime(df_merged['date']) - pd.to_datetime(df_merged['birthday'])).dt.days // 365
df_climber_infoResult = df_merged[['athlete_id','event_id', 'age-at-event','rank','gender','paraclimbing_sport_class', 'discipline']]
df_climber_infoResult = df_climber_infoResult[df_climber_infoResult['rank'] < 999]
df_climber_infoResult = df_climber_infoResult[df_climber_infoResult['age-at-event'] >=5]
df_climber_infoResult.to_csv("./climber_result/age_at_event.csv", index=False)
preview.show_as_courbe(df_climber_infoResult, './fig/rank_at_age_gen.png', 'age-at-event', 'rank') 


# Nettoyage si nécessaire
df_climber_infoResult["handicap_clean"] = df_climber_infoResult["paraclimbing_sport_class"].apply(preview.clean_handicap)
df_climber_infoResult["gender_clean"] = df_climber_infoResult["gender"].str.strip().str.lower()

# Juste les disciplines
disciplines = ["lead", "speed", "boulder"]

for d in disciplines:

    print(f"Processing discipline: {d}")

    # Filtre pour la discipline
    df_discipline = df_climber_infoResult[df_climber_infoResult["discipline"] == d]

    # Rien à tracer ?
    if df_discipline.empty:
        print(f"  → Aucun résultat pour {d}")
        continue

    # Génération du graphique
    preview.show_as_courbe(df_discipline, f"./fig/{d}.png", "age-at-event", "rank")
'''




'''
df_climber_infoResult["handicap_clean"] = df_climber_infoResult["paraclimbing_sport_class"].apply(preview.clean_handicap)
df_climber_infoResult["gender_clean"] = df_climber_infoResult["gender"].str.strip().str.lower()
# On groupe directement
grouped = df_climber_infoResult.groupby(["gender_clean", "handicap_clean"])
for (gender, handicap), df_group in grouped:

    print(f"Processing group: {gender} / {handicap}")

    # Dossier du groupe
    group_dir = f'./fig/analysis/{gender}/{handicap}'
    os.makedirs(group_dir, exist_ok=True)

    # Filtrer les résultats de compétition uniquement pour ce groupe
    df_result_group = df_climber_infoResult[df_climber_infoResult["athlete_id"].isin(df_group["athlete_id"])]

    # Par discipline
    df_lead    = df_result_group[df_result_group["discipline"] == "lead"]
    df_speed   = df_result_group[df_result_group["discipline"] == "speed"]
    df_boulder = df_result_group[df_result_group["discipline"] == "boulder"]

    # Générer graphiques pour CHAQUE GROUPE
    if not df_lead.empty:
        preview.show_as_courbe(df_lead, f"{group_dir}/lead.png", "age-at-event", "rank")

    if not df_speed.empty:
        preview.show_as_courbe(df_speed, f"{group_dir}/speed.png", "age-at-event", "rank")

    if not df_boulder.empty:
        preview.show_as_courbe(df_boulder, f"{group_dir}/boulder.png", "age-at-event", "rank")
'''



'''
for athlete_id in df_climber_infoResult['athlete_id'].unique():

    # Filtrer uniquement cet athlète
    df_climber_id = correction.extract_result(df_climber_infoResult, 'athlete_id', athlete_id)

    print("Processing athlete:", athlete_id)

    # Récupérer genre + handicap depuis le CSV
    gender = preview.get_athlete_info(df_climber_infoResult, athlete_id, 'gender')
    handicap = preview.get_athlete_info(df_climber_infoResult, athlete_id, 'paraclimbing_sport_class')

    # Construire le chemin dynamique
    athlete_dir = f'./fig/analysis/{gender}/{handicap}/athlete_score_{athlete_id}'
    os.makedirs(athlete_dir, exist_ok=True)

    # Filtrer par discipline (dans df_climber_id !)
    df_lead = correction.extract_result(df_climber_id, 'discipline', 'lead')
    df_speed = correction.extract_result(df_climber_id, 'discipline', 'speed')
    df_boulder = correction.extract_result(df_climber_id, 'discipline', 'boulder')

    # Générer les graphiques
    if not df_lead.empty:
        preview.show_as_courbe(df_lead, f'{athlete_dir}/lead.png', 'age-at-event', 'rank')

    if not df_speed.empty:
        preview.show_as_courbe(df_speed, f'{athlete_dir}/speed.png', 'age-at-event', 'rank')

    if not df_boulder.empty:
        preview.show_as_courbe(df_boulder, f'{athlete_dir}/boulder.png', 'age-at-event', 'rank')




correction.modification_file(df_climb_info, 'age', 0)
correction.modification_file(df_climb_info, 'birthday', '2024-01-01')
correction.modification_file(df_climb_info, 'paraclimbing_sport_class', "no")
correction.modification_file(df_climb_info, 'lastname', "unknown")
correction.impute_missing_value_raisonnable(df_climb_info, 'arm_span')
correction.impute_missing_value_raisonnable(df_climb_info, 'height')
preview.analyze_missing_value(df_climb_info, '_climber_after_correction')
correction.modification_file(df_climb_result, 'event_location', "unknown")
preview.analyze_missing_value(df_climb_result, '_result_after_correction')
#analysis.analyze_correlation(df_climb_info)
#analysis.analyze_correlation(df_climb_result)

for cat in df_climb_result['paraclimbing_sport_class'].unique():
    os.makedirs('./fig/analysis/paraclimbing_sport_class_'+str(cat), exist_ok=True)
    df_climber_cat= ec.extract_result(df_climb_result,'paraclimbing_sport_class', cat)
    

for athlete_id in df_climb_info['athlete_id'].unique():
    df_climber_id= ec.extract_result(df_climb_result,'athlete_id', athlete_id)
    print (athlete_id)
    os.makedirs('./fig/analysis/athlete_score_'+str(athlete_id), exist_ok=True)
    df_lead_category= ec.extract_result(df_test,'discipline', 'lead')
    df_speed_category= ec.extract_result(df_test,'discipline', 'speed')
    df_boulder_category= ec.extract_result(df_test,'discipline', 'boulder')
    if not df_lead_category.empty:
        preview.show_as_courbe(df_lead_category, './fig/analysis/athlete_score_'+str(athlete_id)+'/lead'+'.png')
    if not df_speed_category.empty:
        preview.show_as_courbe(df_speed_category, './fig/analysis/athlete_score_'+str(athlete_id)+'/speed'+'.png')
    if not df_boulder_category.empty:
        preview.show_as_courbe(df_boulder_category, './fig/analysis/athlete_score_'+str(athlete_id)+'/boulder'+'.png')
'''

#courbe de chaque athlete en fonction de son genre, la cathegorie, le handicap 
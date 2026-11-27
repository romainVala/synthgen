#!/usr/bin/env bash

# ===== VALEURS PAR DÉFAUT =====
dnum=2
nbcon=3
anotype=(1 2 3)
config=config.ini
subject=0
# ===== GESTION DES OPTIONS =====
while getopts "d:z:c:s:a:h" opt; do
  case $opt in
    d)
      dnum="$OPTARG"
      ;;
    z)
      nbcon="$OPTARG"
      ;;
    c)
      config="$OPTARG"
      ;;
    s)
      subject="$OPTARG"
      ;;
    a)
      # Convertit la chaîne "1 3" en tableau bash (1 3)
      read -ra anotype <<< "$OPTARG"
      ;;
    h)
      echo "Usage: $0 [-d dnum] [-z nbcon] [-a \"anomaly_list\"]"
      echo ""
      echo "Options :"
      echo "  -d    Indice du dataset (1-5, défaut: 2)"
      echo "  -z    Nombre de contrastes (défaut: 3)"
      echo "  -a    Liste des anomalies à générer (défaut: 1 2 3)"
      echo "  -c    config file"
      echo "        Exemples: -a \"1 3\"    ou    -a \"2\""
      exit 0
      ;;
    \?)
      echo "Option invalide: -$OPTARG" >&2
      exit 1
      ;;
    :)
      echo "L'option -$OPTARG demande un argument." >&2
      exit 1
      ;;
  esac
done

# ===== LOGIQUE PRINCIPALE =====
DSNAME=(mida vascular skull bigBrain allen vascular2)
dname=${DSNAME[$dnum-1]}

echo "Dataset : $dname"
echo "Anomalies demandées : ${anotype[*]}"

root_prog=/network/iss/cenir/software/irm/toolbox_python/romain/ines/Synthetic-mri-generator
working_dir=/network/iss/cenir/analyse/irm/users/romain.valabregue/PVsynth/training_saved_sample/SynthGenerator/labelAllen_v1/data/${dname}

# Boucle sur les éléments du tableau anotype
for nba in "${anotype[@]}"
do
    WD="${working_dir}/Ano${nba}"
    mkdir -p "$WD"
    
    echo "Strating GENERATION Anomali [$nba] "
    echo python "${root_prog}/generate.py" -o "$WD"  -d "${dnum}"  -c "${config}" -a "$nba"  -z "${nbcon}" -s "${subject}"
    python "${root_prog}/generate.py" -o "$WD"  -d "${dnum}"  -c "${config}" -a "$nba"  -z "${nbcon}" -s "${subject}"
done

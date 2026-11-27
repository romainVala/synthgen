queue=compute
jobarray=1-100
cpu_per_task=16 
timelim=1-00:00:00
mem=70000
job_maindir=/network/iss/cenir/analyse/irm/users/romain.valabregue/PVsynth/training_saved_sample/SynthGenerator/labelAllen_v1/job
jobdir=$(job_maindir)/$(DSname)
DSnum=1
nbcon=3
space := $(empty) $(empty)
ano_compact := $(subst $(space),,$(ano))
#config=/network/iss/opendata/data/template/siam_label/v4.2/configs/configs.ini
config=/network/iss/cenir/analyse/irm/users/romain.valabregue/PVsynth/training_saved_sample/SynthGenerator/labelAllen_v1/configs/configs.ini
subject=1
ano=1
ano_compact=$(ano)

SKULL_SUBJECTS := 1 2 3 4 5 6
.PHONY: skull $(addprefix sub_skull,$(SKULL_SUBJECTS))

sub_skull: $(addprefix sub_skull,$(SKULL_SUBJECTS))

VASC_SUBJECTS := 1 2 3 4 
.PHONY: vasc $(addprefix sub_vasc,$(VASC_SUBJECTS))

sub_vasc: $(addprefix sub_vasc,$(VASC_SUBJECTS))


MIDA_SUBJECTS := 1 2
.PHONY: mida $(addprefix sub_mida,$(MIDA_SUBJECTS))

sub_mida: $(addprefix sub_mida,$(MIDA_SUBJECTS))

#for Ano2 skull and vas mem < 60 G

$(addprefix sub_skull,$(SKULL_SUBJECTS)):
	$(MAKE) submit DSname=skull DSnum=3 mem=140000 cpu_per_task=8  subject=$(subst sub_skull,,$@)

$(addprefix sub_vasc,$(VASC_SUBJECTS)):
	$(MAKE) submit DSname=vascular DSnum=2 mem=100000 cpu_per_task=8 subject=$(subst sub_vasc,,$@)

$(addprefix sub_mida,$(MIDA_SUBJECTS)):
	$(MAKE) submit DSname=mida DSnum=1 mem=80000 subject=$(subst sub_mida,,$@)

#mem require for allen  full pool wass 100 G for vas 150 for skull

#sub_skull:
#	$(MAKE) submit DSname=skull DSnum=3  mem=100000

#sub_mida:
#	$(MAKE) submit DSname=mida  DSnum=1  mem=60000

#sub_vascular:
#	$(MAKE) submit DSname=vascular DSnum=2  mem=190000 
#sub_vascular2:
#	$(MAKE) submit DSname=vascular2 DSnum=6  mem=100000
sub_bigBrain:
	$(MAKE) submit DSname=bigBrain mem=180000 queue=gpu-cenir DSnum=4
sub_allen:
	$(MAKE) submit DSname=allen DSnum=5 mem=70000

# lance sub_skull pour les sujets 0,1,2,3,4
#skull:
#	@for s in 0 1 2 3 4; do \
#		echo ">>> Submit skull subject=$$s"; \
#		$(MAKE) submit DSname=skull DSnum=3 mem=90000 subject=$$s; \
#	done
test:
	${MAKE} sub_mida1 jobarray=1-5 ano=2
sub_all:
	$(MAKE) sub_mida
	$(MAKE) sub_vascular
	$(MAKE) sub_allen
	$(MAKE) sub_vascular2
	$(MAKE) sub_skull
#	$(MAKE) sub_bigBrain


sub_alleq:
	$(MAKE) sub_mida
	$(MAKE) sub_vascular
	$(MAKE) sub_vascular2
	$(MAKE) sub_skull
	$(MAKE) sub_allen
	$(MAKE) sub_mida
	$(MAKE) sub_vascular
	$(MAKE) sub_vascular2
	$(MAKE) sub_allen
	$(MAKE) sub_allen
	$(MAKE) sub_allen
	$(MAKE) sub_vascular2
	$(MAKE) sub_mida1

submit:
	jobdir=$(job_maindir)/$(DSname)
	[ -e $(jobdir) ] || mkdir -p $(jobdir)
	sbatch -p $(queue) --array=$(jobarray) --cpus-per-task=$(cpu_per_task) -t $(timelim) --mem $(mem) \
		--job-name=$(DSname)_A$(ano_compact)_S$(subject) \
		-o $(jobdir)/$(DSname)_A$(ano_compact)_S$(subject)_rrr-%A_%a.log \
		-e $(jobdir)/$(DSname)_A$(ano_compact)_S$(subject)_rrr-%A_%a.err \
		generation_ano.sh -d $(DSnum) -z $(nbcon) -a "$(ano)" -c "$(config)" -s "$(subject)"

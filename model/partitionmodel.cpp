/***************************************************************************
 *   Copyright (C) 2009 by BUI Quang Minh   *
 *   minh.bui@univie.ac.at   *
 *                                                                         *
 *   This program is free software; you can redistribute it and/or modify  *
 *   it under the terms of the GNU General Public License as published by  *
 *   the Free Software Foundation; either version 2 of the License, or     *
 *   (at your option) any later version.                                   *
 *                                                                         *
 *   This program is distributed in the hope that it will be useful,       *
 *   but WITHOUT ANY WARRANTY; without even the implied warranty of        *
 *   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the         *
 *   GNU General Public License for more details.                          *
 *                                                                         *
 *   You should have received a copy of the GNU General Public License     *
 *   along with this program; if not, write to the                         *
 *   Free Software Foundation, Inc.,                                       *
 *   59 Temple Place - Suite 330, Boston, MA  02111-1307, USA.             *
 ***************************************************************************/
#include "partitionmodel.h"
#include "alignment/superalignment.h"
#include "alignment/alignmentpairwise.h"
#include "model/rategamma.h"
#include "model/modelmarkov.h"

PartitionModel::PartitionModel()
        : ModelFactory()
{
	linked_alpha = -1.0;
    opt_gamma_invar = false;
    partLike = nullptr;
}

PartitionModel::PartitionModel(Params &params, PhyloSuperTree *tree, ModelsBlock *models_block)
        : ModelFactory()
{
	store_trans_matrix = params.store_trans_matrix;
	is_storing = false;
	joint_optimize = params.optimize_model_rate_joint;
	fused_mix_rate = false;
    linked_alpha = -1.0;
    opt_gamma_invar = false;

	// create dummy model
	model = new ModelSubst(tree->aln->num_states);
	site_rate = new RateHeterogeneity();
	site_rate->setTree(tree);
    
    // create an array to store the log-likelihood for each partition
    partLike = new double[tree->size()];

//    string model_name = params.model_name;
    PhyloSuperTree::iterator it;
    int part;
    if (params.link_alpha) {
        params.gamma_shape = fabs(params.gamma_shape);
        linked_alpha = params.gamma_shape;
    }
    double init_by_divmat = false;
    if (params.model_name_init && strcmp(params.model_name_init, "DIVMAT") == 0) {
        init_by_divmat = true;
        params.model_name_init = nullptr;
    }
    for (it = tree->begin(), part = 0; it != tree->end(); it++, part++) {
        ASSERT(!((*it)->getModelFactory()));
        string model_name = (*it)->aln->model_name;
        if (model_name == "") // if empty, take model name from command option
        	model_name = params.model_name;
        if ((*it)->isTreeMix()) {
            ((IQTreeMixHmm*)(*it))->initializeModel(params, model_name, models_block);
        } else {
            (*it)->setModelFactory(new ModelFactory(params, model_name, (*it), models_block));
            (*it)->setModel((*it)->getModelFactory()->model);
            (*it)->setRate((*it)->getModelFactory()->site_rate);

            // link models between partitions
            if (params.link_model) {
                (*it)->getModel()->fixParameters(true);
                if (linked_models.find((*it)->getModel()->getName()) == linked_models.end()) {
                    linked_models[(*it)->getModel()->getName()] = (*it)->getModel();
                }
            } else if ((*it)->aln->getNSeq() < tree->aln->getNSeq() && params.partition_type != TOPO_UNLINKED &&
                       (*it)->getModel()->freq_type == FREQ_EMPIRICAL && (*it)->aln->seq_type != SEQ_CODON) {
                // modify state_freq to account for empty sequences
                (*it)->aln->computeStateFreq((*it)->getModel()->state_freq, (*it)->aln->getNSite() * (tree->aln->getNSeq() - (*it)->aln->getNSeq()));
                (*it)->getModel()->decomposeRateMatrix();
            }
        }
        
        //string taxa_set = ((SuperAlignment*)tree->aln)->getPattern(part);
        //(*it)->copyTree(tree, taxa_set);
        //(*it)->drawTree(cout);
    }
    if (init_by_divmat) {
        ASSERT(0 && "init_by_div_mat not working");
        int nstates = linked_models.begin()->second->num_states;
        double *pair_freq = new double[nstates * nstates];
        double *state_freq = new double[nstates];
        tree->aln->computeDivergenceMatrix(pair_freq, state_freq);
        /*
        MatrixXd divmat = Map<Matrix<double,Dynamic, Dynamic, RowMajor> > (pair_freq, nstates, nstates);
        cout << "DivMat: " << endl << divmat << endl;
        auto pi = Map<VectorXd>(state_freq, nstates);
        MatrixXd Q = (pi.asDiagonal() * divmat).log();
        cout << "Q: " << endl << Q << endl;
        cout << "rowsum: " << Q.rowwise().sum() << endl;
        Map<Matrix<double,Dynamic, Dynamic, RowMajor> >(pair_freq, nstates, nstates) = Q;
         */
        ((ModelMarkov*)linked_models.begin()->second)->setFullRateMatrix(pair_freq, state_freq);
        ((ModelMarkov*)linked_models.begin()->second)->decomposeRateMatrix();
        delete [] state_freq;
        delete [] pair_freq;

    } else
    for (auto mit = linked_models.begin(); mit != linked_models.end(); mit++) {
        PhyloSuperTree *stree = (PhyloSuperTree*)site_rate->phylo_tree;
        if (mit->second->freq_type != FREQ_ESTIMATE && mit->second->freq_type != FREQ_EMPIRICAL)
            continue;
        // count state occurrences
        size_t *sum_state_counts = nullptr;
        int num_parts = 0;
        for (it = stree->begin(); it != stree->end(); it++) {
            if ((*it)->getModel()->getName() == mit->second->getName()) {
                num_parts++;
                if ((*it)->aln->seq_type == SEQ_CODON)
                    outError("Linking codon models not supported");
                if ((*it)->aln->seq_type == SEQ_POMO)
                    outError("Linking POMO models not supported");
                size_t state_counts[(*it)->aln->STATE_UNKNOWN+1];
                size_t unknown_states = 0;
                if( params.partition_type != TOPO_UNLINKED)
                    unknown_states = (*it)->aln->getNSite() * (tree->aln->getNSeq() - (*it)->aln->getNSeq());
                (*it)->aln->countStates(state_counts, unknown_states);
                if (!sum_state_counts) {
                    sum_state_counts = new size_t[(*it)->aln->STATE_UNKNOWN+1];
                    memset(sum_state_counts, 0, sizeof(size_t)*((*it)->aln->STATE_UNKNOWN+1));
                }
                for (int state = 0; state <= (*it)->aln->STATE_UNKNOWN; ++state) {
                    sum_state_counts[state] += state_counts[state];
                }
            }
        }
        cout << "Linking " << mit->first << " model across " << num_parts << " partitions" << endl;
        int nstates = mit->second->num_states;
        double sum_state_freq[nstates];
        // convert counts to frequencies
        for (it = stree->begin(); it != stree->end(); it++) {
            if ((*it)->getModel()->getName() == mit->second->getName()) {
                (*it)->aln->convertCountToFreq(sum_state_counts, sum_state_freq);
                break;
            }
        }

        cout << "Mean state frequencies:";
        int prec = cout.precision(8);
        for (int state = 0; state < mit->second->num_states; state++)
            cout << " " << sum_state_freq[state];
        cout << endl;
        cout.precision(prec);

        for (it = stree->begin(); it != stree->end(); it++)
            if ((*it)->getModel()->getName() == mit->second->getName()) {
                ((ModelMarkov*)(*it)->getModel())->adaptStateFrequency(sum_state_freq);
                (*it)->getModel()->decomposeRateMatrix();
            }
        delete [] sum_state_counts;
    }
}

void PartitionModel::setCheckpoint(Checkpoint *checkpoint) {
	ModelFactory::setCheckpoint(checkpoint);
    PhyloSuperTree *tree = (PhyloSuperTree*)site_rate->getTree();
    for (PhyloSuperTree::iterator it = tree->begin(); it != tree->end(); it++)
		(*it)->getModelFactory()->setCheckpoint(checkpoint);
}

void PartitionModel::startCheckpoint() {
    checkpoint->startStruct("PartitionModel");
}

void PartitionModel::saveCheckpoint() {
    startCheckpoint();
    CKP_SAVE(linked_alpha);
    for (auto it = linked_models.begin(); it != linked_models.end(); it++) {
        checkpoint->startStruct(it->first);
        bool fixed = it->second->fixParameters(false);
        it->second->saveCheckpoint();
        it->second->fixParameters(fixed);
        checkpoint->endStruct();
    }
    PhyloSuperTree *tree = (PhyloSuperTree*)site_rate->getTree();
    int part = 0;
    for (PhyloSuperTree::iterator it = tree->begin(); it != tree->end(); it++, part++) {
        checkpoint->startStruct((*it)->aln->name);
        (*it)->getModelFactory()->saveCheckpoint();
        checkpoint->endStruct();
    }
    endCheckpoint();

    CheckpointFactory::saveCheckpoint();
}

void PartitionModel::restoreCheckpoint() {
    CheckpointFactory::restoreCheckpoint();
    startCheckpoint();
    CKP_RESTORE(linked_alpha);

    PhyloSuperTree *tree = (PhyloSuperTree*)site_rate->getTree();
    int part = 0;
    for (PhyloSuperTree::iterator it = tree->begin(); it != tree->end(); it++, part++) {
        checkpoint->startStruct((*it)->aln->name);
        (*it)->getModelFactory()->restoreCheckpoint();
        checkpoint->endStruct();
    }

    // restore linked models
    for (auto it = linked_models.begin(); it != linked_models.end(); it++) {
        checkpoint->startStruct(it->first);
        for (auto tit = tree->begin(); tit != tree->end(); tit++)
            if ((*tit)->getModel()->getName() == it->first) {
                bool fixed = (*tit)->getModel()->fixParameters(false);
                (*tit)->getModel()->restoreCheckpoint();
                (*tit)->getModel()->fixParameters(fixed);
            }
        checkpoint->endStruct();
    }
    
    endCheckpoint();
}

bool PartitionModel::isReversible() {
    // check that all sub-models must be reversible
    PhyloSuperTree *super_tree = (PhyloSuperTree*)site_rate->getTree();
    for (auto tree : *super_tree) {
        if (!tree->getModelFactory()->isReversible())
            return false; // at least one sub-model is non-reversible
    }
    return true;
}

int PartitionModel::getNParameters(int brlen_type) {
    PhyloSuperTree *tree = (PhyloSuperTree*)site_rate->getTree();
	int df = 0;
    for (PhyloSuperTree::iterator it = tree->begin(); it != tree->end(); it++) {
    	df += (*it)->getModelFactory()->getNParameters(brlen_type);
    }
    if (linked_alpha > 0)
        df ++;
    for (auto it = linked_models.begin(); it != linked_models.end(); it++) {
        bool fixed = it->second->fixParameters(false);
        df += it->second->getNDim() + it->second->getNDimFreq();
        it->second->fixParameters(fixed);
    }
    return df;
}

double PartitionModel::computeFunction(double shape) {
    PhyloSuperTree *tree = (PhyloSuperTree*)site_rate->getTree();
    double res = 0.0;
    int ntrees = tree->size();
    linked_alpha = shape;
    if (tree->part_order.empty()) tree->computePartitionOrder();
#ifdef _OPENMP
#pragma omp parallel for reduction(+: res) schedule(dynamic) if(tree->num_threads > 1)
#endif
    for (int j = 0; j < ntrees; j++) {
        int i = tree->part_order[j];
        if (tree->at(i)->getRate()->isGammaRate())
            res += tree->at(i)->getRate()->computeFunction(shape);
    }
    if (res == 0.0) {
        outError("No partition has Gamma rate heterogeneity!");
    }
	return res;
}

double PartitionModel::optimizeLinkedAlpha(bool write_info, double gradient_epsilon) {
    if (write_info) {
        cout << "Optimizing linked gamma shape..." << endl;
    }
	double negative_lh;
	double current_shape = linked_alpha;
	double ferror, optx;
	optx = minimizeOneDimen(site_rate->getTree()->params->min_gamma_shape, current_shape, MAX_GAMMA_SHAPE, max(gradient_epsilon, TOL_GAMMA_SHAPE), &negative_lh, &ferror);
    double tree_lh = site_rate->getTree()->computeLikelihood();
    if (write_info) {
        cout << "Linked alpha across partitions: " << linked_alpha << endl;
        cout << "Linked alpha log-likelihood: " << tree_lh << endl;
    }
	return tree_lh;
    
}

int PartitionModel::getNDim() {
    return model->getNDim();
}

double PartitionModel::targetFunk(double x[]) {
    PhyloSuperTree *tree = (PhyloSuperTree*)site_rate->getTree();
    
    double res = 0;
    int ntrees = tree->size();
    if (tree->part_order.empty()) tree->computePartitionOrder();
    string modelname = model->getName();
    
    // reset the array to store the log-likelihoods for each partition
    memset(partLike, 0, sizeof(double) * ntrees);
    
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) if(tree->num_threads > 1)
    #endif
    for (int j = 0; j < ntrees; j++) {
        
        int i = tree->part_order[j];
        ModelSubst *part_model = tree->at(i)->getModel();

        if (part_model->getName() != modelname)
            continue;

        bool fixed = part_model->fixParameters(false);
        double ans = part_model->targetFunk(x);
        part_model->fixParameters(fixed);
        partLike[j] = ans;
    }
    
    // calculate the sum
    // different order of the computation due to
    // openmp will not affect the value
    res = 0.0;
    for (int j = 0; j < ntrees; j++) {
        res += partLike[j];
    }
    
    if (res == 0.0)
        outError("No partition has model ", model->getName());
    return res;
}

// The likelihood kernel indexes ASC patterns by the tips and sites of the
// evaluation tree. Only the fitted substitution and rate parameters are shared.
static unique_ptr<ModelFactory> makeMarginalAscFactory(ModelFactory &fitted, Alignment &data,
                                                       bool add_gappy_taxon) {
    unique_ptr<ModelFactory> dest(new ModelFactory());
    dest->model = fitted.model;
    dest->site_rate = fitted.site_rate;
    dest->fused_mix_rate = fitted.fused_mix_rate;
    dest->is_continuous_gamma = fitted.is_continuous_gamma;
    dest->setASC(fitted.getASC());
    if (dest->getASC() == ASC_VARIANT) {
        // Preserve the constant states excluded by the fitted Lewis model,
        // even when one of those states is observed as constant in the data.
        for (const Pattern &constant : fitted.unobserved_ptns) {
            dest->unobserved_ptns.emplace_back();
            dest->unobserved_ptns.back().assign(data.getNSeq(), constant.front());
        }
    } else {
        // Holder's correction also depends on the data's site-specific gaps.
        data.getUnobservedConstPatterns(dest->getASC(), dest->unobserved_ptns);
    }
    if (add_gappy_taxon)
        for (Pattern &pattern : dest->unobserved_ptns)
            pattern.push_back(data.STATE_UNKNOWN);
    return dest;
}

double PartitionModel::computeMarginalLhForPartitions(vector<int> &part_indices, bool remove_empty_seq) {
    PhyloSuperTree *tree = (PhyloSuperTree*)site_rate->getTree();
    int nparts = part_indices.size();

    // all partitions in part_indices should have the same sequence type
    SeqType seqtype = tree->at(part_indices[0])->aln->seq_type;

    // ambigious states may be used in the calculation
    int ambi_aa[] = {
            2, 3, //4+8, // B = N or D
            5, 6, //32+64, // Z = Q or E
            9, 10 //512+1024 // U = I or L
    };

    vector<double> weight_array, log_weight_array;
    double sum_sites = 0.0;

    // Weight each model partition by its fraction of the sites.
    for (int j = 0; j < nparts; j++) {
        int part_sites = tree->at(part_indices[j])->getAlnNSite();
        weight_array.push_back(part_sites);
        sum_sites += part_sites;
    }
    for (int j = 0; j < nparts; j++) {
        weight_array[j] /= sum_sites;
    }
    for (int j = 0; j < nparts; j++) {
        log_weight_array.push_back(log(weight_array[j]));
    }

    //get sets of taxa for each partition tree in advance
    vector<StrVector> t_seqs_vec_array(nparts);
    vector<set<string> > t_seqs_set_array(nparts);
    const bool linked_lengths = tree->params->partition_type == BRLEN_SCALE ||
                                tree->params->partition_type == BRLEN_FIX;

    if (remove_empty_seq) {
        for (int j = 0; j < nparts; j++) {
            PhyloTree *t = tree->at(part_indices[j]);
            t_seqs_vec_array[j] = t->aln->getSeqNames();
            t_seqs_set_array[j].insert(t_seqs_vec_array[j].begin(), t_seqs_vec_array[j].end());
        }
    } else {
        for (int j = 0; j < nparts; j++) {
            Alignment *orig_aln = tree->at(part_indices[j])->aln;
            Alignment *part_aln = orig_aln->removeGappySeq(false);
            t_seqs_vec_array[j] = part_aln->getSeqNames();
            t_seqs_set_array[j].insert(t_seqs_vec_array[j].begin(), t_seqs_vec_array[j].end());
            // removeGappySeq returns a NEW alignment only when it drops gap-only seqs
            // (otherwise it returns the original); free it just in that case to avoid a leak
            if (part_aln != orig_aln)
                delete part_aln;
        }
    }

    // collect the (j,k) columns still to compute into one flat list
    vector<int> nptn_arr(nparts);
    vector<IntVector> ptn_rep_arr(nparts);
    // Each column points either to persistent cache storage or to this call's scratch space.
    vector<vector<double*>> columns(nparts, vector<double*>(nparts));
    vector<unique_ptr<double[]>> scratch(nparts);
    vector<bool> cache_block(nparts);
    int cached_blocks = 0;
    for (int k = 0; k < nparts; ++k) {
        cache_block[k] = maic_cache && (!maic_blocks || maic_blocks->count(tree->at(part_indices[k])->aln->name));
        if (cache_block[k])
            ++cached_blocks;
    }
    vector<pair<int,int> > todo;                 // (j,k) columns to compute
    for (int j = 0; j < nparts; j++) {
        Alignment *tree1_aln = tree->at(part_indices[j])->aln;
        int tree1_nsite = tree1_aln->getNSite();
        int tree1_nptn  = tree1_aln->getNPattern();
        nptn_arr[j] = tree1_nptn;

        // representative site per pattern (marginal lh depends only on the pattern)
        ptn_rep_arr[j].assign(tree1_nptn, -1);
        for (int l = 0; l < tree1_nsite; l++) {
            int pid = tree1_aln->getPatternID(l);
            if (ptn_rep_arr[j][pid] < 0) ptn_rep_arr[j][pid] = l;
        }

        int scratch_columns = cache_block[j] ? nparts - cached_blocks : nparts;
        if (scratch_columns)
            scratch[j].reset(new double[(size_t)scratch_columns * tree1_nptn]);
        size_t offset = 0;
        for (int k = 0; k < nparts; ++k) {
            if (cache_block[j] && cache_block[k]) {
                string key = tree1_aln->name + '\x01' + tree->at(part_indices[k])->aln->name;
                auto it = maic_cache->lower_bound(key);
                if (it != maic_cache->end() && it->first == key) {
                    columns[j][k] = it->second.data();
                    continue;
                }
                // Allocate cache misses before the parallel loop. Each job writes one column.
                it = maic_cache->emplace_hint(it, std::move(key), vector<double>(tree1_nptn));
                columns[j][k] = it->second.data();
            } else {
                columns[j][k] = scratch[j].get() + offset;
                offset += tree1_nptn;
            }
            todo.emplace_back(j, k);
        }
    }

    // (Unlinked model only) Build each model partition tree (tree 2) once if a pending tree1 needs extra taxa.
    vector<unique_ptr<PhyloTree>> extended_trees(nparts);
    if (tree->params->partition_type == BRLEN_OPTIMIZE) {
        for (const auto &column : todo) {
            int k = column.second;
            const auto &tree1_taxa = t_seqs_set_array[column.first];
            const auto &tree2_taxa = t_seqs_set_array[k];
            if (extended_trees[k] || includes(tree2_taxa.begin(), tree2_taxa.end(),
                                              tree1_taxa.begin(), tree1_taxa.end()))
                continue;
            PhyloTree *tree2 = tree->at(part_indices[k]);
            extended_trees[k] = extendUnlinkedTree(tree, tree2, tree2_taxa);
        }
    }

    // In each pending (j, k) pair, j supplies the data and k supplies the model and tree.
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(tree->num_threads > 1)
#endif
        for (int t = 0; t < (int)todo.size(); t++) {
            int j = todo[t].first;
            int k = todo[t].second;
            Alignment *tree1_aln = tree->at(part_indices[j])->aln;
            int tree1_nptn = nptn_arr[j];
            IntVector &ptn_rep_site = ptn_rep_arr[j];
            StrVector &tree1_seqs = t_seqs_vec_array[j];
            double *lh_column = columns[j][k];
            PhyloTree *tree2 = tree->at(part_indices[k]);

            // Get the taxa only appears in tree1
            const auto &tree2_taxa = t_seqs_set_array[k];
            bool extend_tree = false;
            set<string> evaluated_taxa;
            IntVector evaluated_ids, frequency_only_ids;
            for (const string &seq_name : tree1_seqs) {
                int seq_id = tree1_aln->getSeqID(seq_name);
                if (!tree2_taxa.count(seq_name)) {
                    // Separate partition topologies (-S) have no shared reference tree.
                    if (tree->params->partition_type == TOPO_UNLINKED) {
                        frequency_only_ids.push_back(seq_id);
                        continue;
                    }
                    extend_tree = true;
                }
                evaluated_taxa.insert(seq_name);
                evaluated_ids.push_back(seq_id);
            }

            const bool use_tree = evaluated_ids.size() > 1 ||
                (evaluated_ids.size() == 1 && !tree2->getModel()->isReversible());
            if (use_tree) {
                // the gappy-taxon branch below mutates sub_tree1_aln in place, so we must NOT
                // alias tree1_aln when it runs (that would corrupt the shared partition alignment).
                bool gappy_case = (evaluated_ids.size() == 2 && tree2->getModel()->isReversible()) ||
                                  (evaluated_ids.size() == 1 && !tree2->getModel()->isReversible());
                bool own_sub1_aln = evaluated_ids.size() != tree1_aln->getNSeq() || gappy_case;

                // subset tree1_aln (own a private copy unless it is exactly tree1_aln and untouched)
                Alignment *sub_tree1_aln = own_sub1_aln
                    ? tree1_aln->extractSubAlignment(evaluated_ids, 0, 0, nullptr, false)
                    : tree1_aln;

                PhyloTree *branch_source = tree2;
                if (extend_tree)
                    branch_source = linked_lengths ? tree : extended_trees[k].get(); //for linked and proportional model, copy the supertree and scale; for unlinked model, copy the editted tree
                const StrVector &source_taxa = branch_source->aln->getSeqNames();
                // copyTree reads one keep flag per taxon in source-tree alignment order.
                string keep_taxon(source_taxa.size(), 0);
                for (size_t id = 0; id < source_taxa.size(); ++id)
                    keep_taxon[id] = evaluated_taxa.count(source_taxa[id]);

                PhyloTree *sub_tree2 = new PhyloTree();
                sub_tree2->copyTree(branch_source, keep_taxon);
                if (extend_tree && linked_lengths)
                    sub_tree2->scaleLength(tree->part_info[part_indices[k]].part_rate);

                ModelFactory *fitted = tree2->getModelFactory();
                unique_ptr<ModelFactory> data_asc;
                if (fitted->getASC() != ASC_NONE && sub_tree1_aln != tree2->aln)
                    data_asc = makeMarginalAscFactory(*fitted, *sub_tree1_aln, gappy_case);

                if (gappy_case) {
                    // too few taxa for likelihood kernel; add a gappy taxon with all-unknown states
                    string gappy_seq = "gappy_seq";
                    sub_tree1_aln->addSeqName(gappy_seq);
                    for (size_t patt = 0; patt < sub_tree1_aln->size(); ++patt) {
                        sub_tree1_aln->at(patt).push_back(sub_tree1_aln->STATE_UNKNOWN);
                    }

                    // add a gappy taxon with 0 branch length to the sub_tree
                    Node *inter_node = sub_tree2->newNode();
                    Node *gappy_taxon = sub_tree2->newNode(-1, "gappy_seq");
                    string first_seq = *evaluated_taxa.begin();
                    Node *node1 = sub_tree2->findLeafName(first_seq);
                    Node *node2 = node1->neighbors[0]->node;
                    double half_branch = node1->neighbors[0]->length / 2.0;

                    node1->updateNeighbor(node2, inter_node, half_branch);
                    node2->updateNeighbor(node1, inter_node, half_branch);
                    inter_node->addNeighbor(node1, half_branch);
                    inter_node->addNeighbor(node2, half_branch);

                    inter_node->addNeighbor(gappy_taxon, 0);
                    gappy_taxon->addNeighbor(inter_node, 0);
                    sub_tree2->branchNum += 2;
                    sub_tree2->leafNum++;
                    sub_tree2->nodeNum = 2 * sub_tree2->leafNum - 2;
                }

                // link sub_tree2 and sub_tree1_aln
                sub_tree2->setAlignment(sub_tree1_aln);
                sub_tree2->setRootNode(nullptr);
                sub_tree2->setModelFactory(data_asc ? data_asc.get() : fitted);
                sub_tree2->setParams(tree2->params);
                sub_tree2->optimize_by_newton = tree2->params->optimize_by_newton;
                sub_tree2->setLikelihoodKernel(tree2->params->SSE);
                sub_tree2->setNumThreads(tree2->num_threads);
                //sub_tree2->ensureNumberOfThreadsIsSet(nullptr);

                sub_tree2->initializeAllPartialLh();

                //compute pattern log-likelihood
                int nptn = sub_tree1_aln->getNPattern();
                double *ptn_lh_array = new double [nptn];
                sub_tree2->computeLikelihood(ptn_lh_array);

                for (int l = 0; l < tree1_nptn; l++) {
                    int ptn_id = sub_tree1_aln->getPatternID(ptn_rep_site[l]);
                    lh_column[l] = ptn_lh_array[ptn_id];
                }

                //release memory
                if (own_sub1_aln) {
                    delete sub_tree1_aln;
                }
                sub_tree2->setModelFactory(nullptr);
                sub_tree2->aln = nullptr;
                delete sub_tree2;
                delete[] ptn_lh_array;
            } else {
                // With no evaluable tree (such as 1 shared taxon by tree1 and tree2), use the model frequencies for all data taxa.
                std::fill_n(lh_column, tree1_nptn, 0.0);
                frequency_only_ids.clear();
                for (const string &seq_name : tree1_seqs)
                    frequency_only_ids.push_back(tree1_aln->getSeqID(seq_name));
            }

            if (!frequency_only_ids.empty()) {
                const int n_states = tree2->getModel()->num_states;
                vector<double> state_freq(n_states), log_state_freq;
                tree2->getModel()->getStateFrequency(state_freq.data());
                for (double freq : state_freq)
                    log_state_freq.push_back(log(freq));

                for (int l = 0; l < tree1_nptn; l++) {
                    double &site_lh = lh_column[l];
                    const Pattern &p = tree1_aln->at(l);
                    for (int seq_id : frequency_only_ids) {
                        int char_id = p[seq_id];
                        if (char_id < n_states) {
                            site_lh += log_state_freq[char_id];
                        } else {
                            // compute ambiguous frequencies
                            if (seqtype == SEQ_DNA) {
                                int cstate = char_id - n_states + 1;
                                double amb_freq = 0;
                                for (int m = 0; m < n_states; m++) {
                                    if ((cstate) & (1 << m)) {
                                        amb_freq += state_freq[m];
                                    }
                                }
                                site_lh += log(amb_freq);
                            } else if (seqtype == SEQ_PROTEIN) {
                                if (char_id < 23) {
                                    int cstate = char_id - n_states;
                                    double amb_freq = 0;
                                    amb_freq += state_freq[ambi_aa[cstate*2]];
                                    amb_freq += state_freq[ambi_aa[cstate*2+1]];
                                    site_lh += log(amb_freq);
                                }
                            }
                        }
                    }
                }
            }
        }

    // Mix the model columns in their original order, visiting contiguous patterns in each column.
    vector<double> partition_lh(nparts);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(maic_cache && tree->num_threads > 1)
#endif
    for (int j = 0; j < nparts; j++) {
        Alignment *data_aln = tree->at(part_indices[j])->aln;
        int nptn = nptn_arr[j];
        vector<double> max_lh(nptn), sum_lh(nptn, 0.0);
        for (int l = 0; l < nptn; ++l)
            max_lh[l] = log_weight_array[0] + columns[j][0][l];
        for (int k = 1; k < nparts; ++k) {
            const double *column = columns[j][k];
            for (int l = 0; l < nptn; ++l)
                max_lh[l] = max(max_lh[l], log_weight_array[k] + column[l]);
        }
        for (int k = 0; k < nparts; ++k) {
            const double *column = columns[j][k];
            for (int l = 0; l < nptn; ++l)
                sum_lh[l] += exp(log_weight_array[k] + column[l] - max_lh[l]);
        }
        double total = 0.0;
        for (int l = 0; l < nptn; ++l)
            total += (max_lh[l] + log(sum_lh[l])) * data_aln->at(l).frequency;
        partition_lh[j] = total;
    }
    double mix_lh = 0.0;
    for (double part_lh : partition_lh)
        mix_lh += part_lh;
    return mix_lh;
}

double PartitionModel::computeMarginalLh(bool remove_empty_seq) {
    PhyloSuperTree *tree = (PhyloSuperTree*)site_rate->getTree();
    int ntrees = tree->size();

    // group partition indices by sequence type
    map<SeqType, vector<int>> seqtype_groups;
    for (int j = 0; j < ntrees; j++) {
        SeqType st = tree->at(j)->aln->seq_type;
        seqtype_groups[st].push_back(j);
    }

    // compute marginal log-likelihood per data type group and sum
    // weights within each group are partition length / total length of that group
    double total_marginal_lh = 0.0;
    for (auto &group_pair : seqtype_groups) {
        vector<int> &group_indices = group_pair.second;
        total_marginal_lh += computeMarginalLhForPartitions(group_indices, remove_empty_seq);
    }

    return total_marginal_lh;
}

void PartitionModel::setVariables(double *variables) {
    model->setVariables(variables);
}

bool PartitionModel::getVariables(double *variables) {
    bool changed = false;
    PhyloSuperTree *tree = (PhyloSuperTree*)site_rate->getTree();
    for (auto it = tree->begin(); it != tree->end(); it++)
        if ((*it)->getModel()->getName() == model->getName())
            changed |= (*it)->getModel()->getVariables(variables);
    return changed;
}

void PartitionModel::scaleStateFreq(bool sum_one) {
    PhyloSuperTree *tree = (PhyloSuperTree*)site_rate->getTree();
    for (auto it = tree->begin(); it != tree->end(); it++)
        if ((*it)->getModel()->getName() == model->getName())
            ((ModelMarkov*)(*it)->getModel())->scaleStateFreq(sum_one);
}

double PartitionModel::optimizeLinkedModel(bool write_info, double gradient_epsilon) {
    int ndim = getNDim();
    
    // return if nothing to be optimized
    if (ndim == 0) return 0.0;
    
    if (write_info)
        cout << "Optimizing linked " << model->getName() << " parameters across all partitions (" << ndim << " free parameters)" << endl;
    
    if (verbose_mode >= VB_MAX)
        cout << "Optimizing " << model->name << " model parameters..." << endl;
    
    //if (freq_type == FREQ_ESTIMATE) scaleStateFreq(false);
    
    double *variables = new double[ndim+1]; // used for BFGS numerical recipes
    double *variables2 = new double[ndim+1]; // used for L-BFGS-B
    double *upper_bound = new double[ndim+1];
    double *lower_bound = new double[ndim+1];
    bool *bound_check = new bool[ndim+1];
    double score;
    
    
    // by BFGS algorithm
    setVariables(variables);
    setVariables(variables2);
    ((ModelMarkov*)model)->setBounds(lower_bound, upper_bound, bound_check);
    // expand the bound for linked model
//    for (int i = 1; i <= ndim; i++) {
//        lower_bound[i] = MIN_RATE*0.2;
//        upper_bound[i] = MAX_RATE*2.0;
//    }

//    if (Params::getInstance().optimize_alg.find("BFGS-B") == string::npos)
        score = -minimizeMultiDimen(variables, ndim, lower_bound, upper_bound, bound_check, max(gradient_epsilon, TOL_RATE));
//    else
//        score = -L_BFGS_B(ndim, variables+1, lower_bound+1, upper_bound+1, max(gradient_epsilon, TOL_RATE));

    bool changed = getVariables(variables);

    /* 2019-09-05: REMOVED due to numerical issue (NAN) with L-BFGS-B
    // 2017-12-06: more robust optimization using 2 different routines
    // when estimates are at boundary
    score = -minimizeMultiDimen(variables, ndim, lower_bound, upper_bound, bound_check, max(gradient_epsilon, TOL_RATE));
    bool changed = getVariables(variables);
    
    if (model->isUnstableParameters()) {
        // parameters at boundary, restart with L-BFGS-B with parameters2
        double score2 = -L_BFGS_B(ndim, variables2+1, lower_bound+1, upper_bound+1, max(gradient_epsilon, TOL_RATE));
        if (score2 > score+0.1) {
            if (verbose_mode >= VB_MED)
                cout << "NICE: L-BFGS-B found better parameters with LnL=" << score2 << " than BFGS LnL=" << score << endl;
            changed = getVariables(variables2);
            score = score2;
        } else {
            // otherwise, revert what BFGS found
            changed = getVariables(variables);
        }
    }
    */
    
    // BQM 2015-09-07: normalize state_freq
    if (model->isReversible() && model->freq_type == FREQ_ESTIMATE) {
        scaleStateFreq(true);
        changed = true;
    }
    if (changed) {
        PhyloSuperTree *tree = (PhyloSuperTree*)site_rate->getTree();
        for (auto it = tree->begin(); it != tree->end(); it++)
            if ((*it)->getModel()->getName() == model->getName())
                (*it)->getModel()->decomposeRateMatrix();
        site_rate->phylo_tree->clearAllPartialLH();
        score = site_rate->phylo_tree->computeLikelihood();
    }
    
    delete [] bound_check;
    delete [] lower_bound;
    delete [] upper_bound;
    delete [] variables2;
    delete [] variables;
    
    /*
    if (write_info) {
        cout << "Linked-model log-likelihood: " << score << endl;
    }
    */

    return score;
}

double PartitionModel::optimizeLinkedModels(bool write_info, double gradient_epsilon) {
    PhyloSuperTree *tree = (PhyloSuperTree*)site_rate->getTree();
    double tree_lh;
    for (auto it = linked_models.begin(); it != linked_models.end(); it++) {
        ModelSubst *saved_model = model;
        model = it->second;
        PhyloSuperTree::iterator part_tree;
        // un-fix model parameters
        for (part_tree = tree->begin(); part_tree != tree->end(); part_tree++)
            if ((*part_tree)->getModel()->getName() == model->getName())
                (*part_tree)->getModel()->fixParameters(false);
        
        // main call to optimize linked model parameters
        tree_lh = optimizeLinkedModel(write_info, gradient_epsilon);
        
        // fix model parameters again
        for (part_tree = tree->begin(); part_tree != tree->end(); part_tree++)
            if ((*part_tree)->getModel()->getName() == model->getName())
                (*part_tree)->getModel()->fixParameters(true);
        
        saveCheckpoint();
        getCheckpoint()->dump();
        model = saved_model;
    }

    return site_rate->phylo_tree->computeLikelihood();
}

void PartitionModel::reportLinkedModel(ostream &out) {
    if (linked_alpha > 0.0)
        out << "Linked alpha across partitions: " << linked_alpha << endl;
    for (auto it = linked_models.begin(); it != linked_models.end(); it++) {
        out << "Linked model " << it->first << ": " << endl;
        it->second->report(out);
    }
}

bool PartitionModel::isLinkedModel() {
    return Params::getInstance().link_alpha || (linked_models.size()>0);
}

double PartitionModel::optimizeParameters(int fixed_len, bool write_info, double logl_epsilon, double gradient_epsilon) {
    PhyloSuperTree *tree = (PhyloSuperTree*)site_rate->getTree();
    double prev_tree_lh = -DBL_MAX, tree_lh = 0.0;
    int ntrees = tree->size();

    for (int step = 0; step < Params::getInstance().model_opt_steps; step++) {
        tree_lh = 0.0;
        if (tree->part_order.empty()) tree->computePartitionOrder();
#ifdef _OPENMP
#pragma omp parallel for reduction(+: tree_lh) schedule(dynamic) if(tree->num_threads > 1)
#endif
        for (int i = 0; i < ntrees; i++) {
            int part = tree->part_order[i];
            double score;
            if (tree->at(part)->isTreeMix()) {
                ((IQTreeMixHmm*)tree->at(part))->optimizeModelParameters(write_info && verbose_mode >= VB_MED, logl_epsilon);
                score = ((IQTreeMixHmm*)tree->at(part))->getCurScore();
            } else {
                if (opt_gamma_invar)
                    score = tree->at(part)->getModelFactory()->optimizeParametersGammaInvar(fixed_len,
                                                                                            write_info && verbose_mode >= VB_MED,
                                                                                            logl_epsilon/min(ntrees,10), gradient_epsilon/min(ntrees,10));
                else
                    score = tree->at(part)->getModelFactory()->optimizeParameters(fixed_len,
                                                                                  write_info && verbose_mode >= VB_MED,
                                                                                  logl_epsilon/min(ntrees,10), gradient_epsilon/min(ntrees,10));
            }
            tree_lh += score;
            if (write_info)
#ifdef _OPENMP
#pragma omp critical
#endif
            {
                cout << "Partition " << tree->at(part)->aln->name
                << " / Model: " << tree->at(part)->getModelName()
                << " / df: " << tree->at(part)->getModelFactory()->getNParameters(fixed_len)
                << " / LogL: " << score << endl;
            }
        }
        //return ModelFactory::optimizeParameters(fixed_len, write_info);
        
        if (!isLinkedModel())
            break;

        if (verbose_mode >= VB_MED || write_info)
            cout << step+1 << ". Log-likelihood: " << tree_lh << endl;

        // optimize linked alpha
        if (tree->params->link_alpha) {
            tree_lh = optimizeLinkedAlpha(write_info, gradient_epsilon);
        }

        // optimize linked models
        if (!linked_models.empty()) {
            double new_tree_lh = optimizeLinkedModels(write_info, gradient_epsilon);
            ASSERT(new_tree_lh > tree_lh - 0.1);
            tree_lh = new_tree_lh;
        }
        
        if (verbose_mode >= VB_MED || write_info)
            cout << step+1 << ". Log-likelihood: " << tree_lh << endl;

        if (tree_lh-logl_epsilon*10 < prev_tree_lh)
            break;
        prev_tree_lh = tree_lh;
    }
    
    if (verbose_mode >= VB_MED || write_info)
		cout << "Optimal log-likelihood: " << tree_lh << endl;
    // write linked_models
    if (verbose_mode <= VB_MIN && write_info) {
        for (auto it = linked_models.begin(); it != linked_models.end(); it++)
            it->second->writeInfo(cout);
    }
    return tree_lh;
}


double PartitionModel::optimizeParametersGammaInvar(int fixed_len, bool write_info, double logl_epsilon, double gradient_epsilon) {
    opt_gamma_invar = true;
    double tree_lh = optimizeParameters(fixed_len, write_info, logl_epsilon, gradient_epsilon);
    opt_gamma_invar = false;
    return tree_lh;
}


PartitionModel::~PartitionModel()
{
    if (partLike != nullptr)
        delete[] partLike;
}

bool PartitionModel::isUnstableParameters() {
    PhyloSuperTree *tree = (PhyloSuperTree*)site_rate->getTree();

	for (PhyloSuperTree::iterator it = tree->begin(); it != tree->end(); it++)
		if ((*it)->getModelFactory()->isUnstableParameters()) {
			return true;
		}
	return false;
}

/****************************************************/
/* maic computation functions for edge-unlink model */
/****************************************************/

// Return the first rank, last rank and count of tree2 taxa on the node side of this edge.
// Group edges with the same observed taxa on that side: they form one path when
// the tree is pruned to tree2 taxa. Use the same ranks on both trees to match paths.
PartitionModel::TreeClade PartitionModel::collectTreeBranchPath(
        Node *node, Node *parent, const map<string, int> &ranks, map<TreeClade, TreePath> &paths) {
    int first = ranks.size(), last = -1, count = 0;
    if (node->isLeaf()) {
        auto rank = ranks.find(node->name);
        if (rank != ranks.end()) {
            first = last = rank->second;
            count = 1;
        }
    }
    FOR_NEIGHBOR_IT(node, parent, it) {
        auto child = collectTreeBranchPath((*it)->node, node, ranks, paths);
        first = min(first, get<0>(child));
        last = max(last, get<1>(child));
        count += get<2>(child);
    }
    auto clade = make_tuple(first, last, count);
    if (parent && count > 0 && count < ranks.size())
        paths[clade].emplace_back(parent, node);
    return clade;
}

// [-Q and mAIC] Extend the model partition tree (tree 2) to all taxa before pruning it for a data partition.
// Only taxa observed in the model partition constrain its fitted branch lengths.
unique_ptr<PhyloTree> PartitionModel::extendUnlinkedTree(PhyloSuperTree *reference, PhyloTree *tree2,
                                                         const set<string> &tree2_taxa) {
    unique_ptr<PhyloTree> full_tree(new PhyloTree);
    string all_taxa(reference->aln->getNSeq(), 1);
    full_tree->copyTree(reference, all_taxa);
    full_tree->setAlignment(reference->aln);
    if (reference->rescale_codon_brlen && tree2->aln->seq_type == SEQ_CODON)
        full_tree->scaleLength(3.0);

    //rank the full_tree leafs by tree2_taxa
    Node *anchor = full_tree->findLeafName(*tree2_taxa.begin());
    NodeVector leaves;
    full_tree->getTaxa(leaves, anchor);
    map<string, int> ranks;
    for (Node *leaf : leaves) {
        if (tree2_taxa.count(leaf->name) || (tree2->rooted && leaf->name == ROOT_NAME)) {
            int rank = ranks.size();
            ranks.emplace(leaf->name, rank);
        }
    }

    // Match fitted tree2 branches to paths on the full reference tree using tree2 taxa.
    // copy the branch lengths of branches only exit in full tree
    // scale the branch lengths that "cut" by adding a new branch on them.
    map<TreeClade, TreePath> reference_paths, tree2_paths;
    collectTreeBranchPath(anchor, nullptr, ranks, reference_paths);
    collectTreeBranchPath(tree2->findLeafName(anchor->name), nullptr, ranks, tree2_paths);

    for (const auto &entry : tree2_paths) {
        const TreePath &reference_path = reference_paths.at(entry.first);

        double tree2_length = 0.0, reference_length = 0.0;
        for (const Branch &b : entry.second)
            tree2_length += b.first->findNeighbor(b.second)->length;
        for (const Branch &b : reference_path)
            reference_length += b.first->findNeighbor(b.second)->length;
        for (const Branch &b : reference_path) {
            Neighbor *forward = b.first->findNeighbor(b.second);
            // A zero-length reference path has no relative weights.
            double fraction = reference_length > 0.0 ? forward->length / reference_length
                                                     : 1.0 / reference_path.size();
            forward->length = b.second->findNeighbor(b.first)->length = tree2_length * fraction;
        }
    }
    return full_tree;
}

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import numpy as np
from torch_scatter import scatter
from torch.autograd import Variable
from collections import defaultdict
from torch.nn import Parameter
import os
import pickle
import math

class GNNLayer(torch.nn.Module):
    def __init__(self, in_dim, out_dim, attn_dim, n_rel, n_ent, n_node_topk=-1, n_edge_topk=-1, tau=1.0, act=lambda x:x):
        super(GNNLayer, self).__init__()
        self.n_rel       = n_rel
        self.n_ent       = n_ent
        self.in_dim      = in_dim
        self.out_dim     = out_dim
        self.attn_dim    = attn_dim
        self.act         = act
        self.n_node_topk = n_node_topk
        self.n_edge_topk = n_edge_topk
        self.tau         = tau
        self.message_Weight  = nn.Linear(in_dim, in_dim, bias=False)
        self.Ws_attn     = nn.Linear(in_dim, attn_dim, bias=False)
        self.Wr_attn     = nn.Linear(in_dim, attn_dim, bias=False)
        self.Wqr_attn    = nn.Linear(in_dim, attn_dim)
        self.w_alpha     = nn.Linear(attn_dim, 1)
        self.W_h         = nn.Linear(in_dim, out_dim, bias=False)
        self.W_samp      = nn.Linear(in_dim, 1, bias=False)
        
    def train(self, mode=True):
        if not isinstance(mode, bool):
            raise ValueError("training mode is expected to be boolean")
        self.training = mode
        if self.training and self.tau > 0: 
            self.softmax = lambda x : F.gumbel_softmax(x, tau=self.tau, hard=False)
        else:
            self.softmax = lambda x : F.softmax(x, dim=1)
        for module in self.children():
            module.train(mode)
        return self

    def forward(self, rela_embed, entity_embed, layer_num, q_sub, q_rel, hidden, edges, nodes, old_nodes_new_idx, batchsize):
        sub     = edges[:,4]    
        rel     = edges[:,2]    
        obj     = edges[:,5]       
        
        hs      = hidden[sub]       
        hr      = rela_embed(rel)  
        r_idx   = edges[:,0]
        h_qr    = rela_embed(q_rel)[r_idx] 
        n_node  = nodes.shape[0]  

        if layer_num == 0:
            request_same = 0    
            
            tail_nodes_embedding = entity_embed[edges[:,0],edges[:,3],:] 
            head_tail_relembedding = rela_embed(edges[:,2])
            head_idxs = edges[:,4]
            
            if request_same == 0:
                head_nodes_embedding = tail_nodes_embedding - head_tail_relembedding
                head_nodes_embedding = nn.ReLU()(self.message_Weight(head_nodes_embedding))
                head_nodes_scatter = scatter(head_nodes_embedding, index=head_idxs, dim=0, dim_size=batchsize, reduce='sum') 
            else:
                head_nodes_embedding = tail_nodes_embedding - head_tail_relembedding
                alpha_eq = torch.sigmoid(self.w_alpha(nn.ReLU()(self.Ws_attn(tail_nodes_embedding) + self.Wr_attn(head_tail_relembedding) + self.Wqr_attn(h_qr))))
                head_nodes_embedding = alpha_eq * head_nodes_embedding
                head_nodes_scatter = scatter(head_nodes_embedding, index=head_idxs, dim=0, dim_size=batchsize, reduce='sum')
        else:
            head_nodes_scatter = None
        message = hs + hr  
        if self.n_edge_topk > 0:
            alpha          = self.w_alpha(nn.ReLU()(self.Ws_attn(hs) + self.Wr_attn(hr) + self.Wqr_attn(h_qr))).squeeze(-1)
            edge_prob      = F.gumbel_softmax(alpha, tau=1, hard=False)
            topk_index     = torch.argsort(edge_prob, descending=True)[:self.n_edge_topk]
            edge_prob_hard = torch.zeros((alpha.shape[0])).cuda()
            edge_prob_hard[topk_index] = 1
            alpha *= (edge_prob_hard - edge_prob.detach() + edge_prob)
            alpha = torch.sigmoid(alpha).unsqueeze(-1)
        else:
            alpha = torch.sigmoid(self.w_alpha(nn.ReLU()(self.Ws_attn(hs) + self.Wr_attn(hr) + self.Wqr_attn(h_qr)))) 

        message     = alpha * message 
        message_agg = scatter(message, index=obj, dim=0, dim_size=n_node, reduce='sum')
        hidden_new  = self.act(self.W_h(message_agg))
        tmp_diff_node_idx = torch.ones(n_node) 
        tmp_diff_node_idx[old_nodes_new_idx] = 0
        bool_diff_node_idx = tmp_diff_node_idx.bool()
        diff_node = nodes[bool_diff_node_idx]
        diff_node_logit  = self.W_samp(hidden_new[bool_diff_node_idx]).squeeze(-1)
        node_scores = torch.ones((batchsize, self.n_ent)).cuda() * float('-inf')
        node_scores[diff_node[:,0], diff_node[:,1]] = diff_node_logit
        node_scores = self.softmax(node_scores)
        topk_index = torch.topk(node_scores, self.n_node_topk, dim=1).indices.reshape(-1)
        topk_batchidx  = torch.arange(batchsize).repeat(self.n_node_topk,1).T.reshape(-1)
        batch_topk_nodes = torch.zeros((batchsize, self.n_ent))
        batch_topk_nodes[topk_batchidx, topk_index] = 1
        bool_sampled_diff_nodes_idx = batch_topk_nodes[diff_node[:,0], diff_node[:,1]]
        bool_same_node_idx = ~bool_diff_node_idx.cuda() 
        bool_same_node_idx[bool_diff_node_idx] = bool_sampled_diff_nodes_idx
        diff_node_prob_hard = batch_topk_nodes[diff_node[:,0], diff_node[:,1]]
        diff_node_prob = node_scores[diff_node[:,0], diff_node[:,1]]     

        hidden_new[bool_diff_node_idx] *= (diff_node_prob_hard - diff_node_prob.detach() + diff_node_prob).unsqueeze(-1)   
        new_nodes  = nodes[bool_same_node_idx]      
        hidden_new = hidden_new[bool_same_node_idx]

        return hidden_new, new_nodes, bool_same_node_idx, head_nodes_scatter

class GNNModel(torch.nn.Module):
    def __init__(self, params, loader):
        super(GNNModel, self).__init__()
        self.n_layer     = params.n_layer
        self.hidden_dim  = params.hidden_dim
        self.attn_dim    = params.attn_dim
        self.n_ent       = params.n_ent
        self.n_rel       = params.n_rel
        self.n_node_topk = params.n_node_topk
        self.n_edge_topk = params.n_edge_topk
        self.loader      = loader
        self.entity_embed  = nn.Embedding(self.n_ent, self.hidden_dim)    
        self.rela_embed  = nn.Embedding(2*self.n_rel+1, self.hidden_dim)     
        self.convE_0 = False              
        self.loss_ceshi = False        
        self.num_filt = 64
        self.feat_drop = 0.3
        self.hid_drop = 0.3
        self.ker_sz = 5
        self.k_w = 8         
        self.k_h = 8
        
        self.feature_drop	= torch.nn.Dropout(self.feat_drop)
        self.hidden_drop	= torch.nn.Dropout(self.hid_drop)
        if self.convE_0 == True:
            self.m_conv1		= torch.nn.Conv2d(1, out_channels=self.num_filt, kernel_size=(self.ker_sz, self.ker_sz), stride=1, padding=0, bias=False)
            self.bn0		= torch.nn.BatchNorm2d(1)
            self.bn1		= torch.nn.BatchNorm2d(self.num_filt)
            self.bn2		= torch.nn.BatchNorm1d(self.hidden_dim)
            
            flat_sz_h		= int(2*self.k_w) - self.ker_sz + 1
            flat_sz_w		= self.k_h 	    - self.ker_sz + 1
            self.flat_sz		= flat_sz_h*flat_sz_w*self.num_filt
            self.fc			= torch.nn.Linear(self.flat_sz, self.hidden_dim)
        else:
            self.ker_sz = 3
            self.m_conv1		= torch.nn.Conv1d(2, self.num_filt, self.ker_sz, stride=1, padding= int(math.floor(self.ker_sz/2)))
            self.bn0		= torch.nn.BatchNorm1d(2)
            self.bn1		= torch.nn.BatchNorm1d(self.num_filt)
            self.bn2		= torch.nn.BatchNorm1d(self.hidden_dim)
            self.fc			= torch.nn.Linear(self.num_filt*self.hidden_dim, self.hidden_dim)
            
        self.register_parameter('bias', Parameter(torch.zeros(self.n_ent)))
        

        self.bceloss = nn.BCELoss()

        acts = {'relu': nn.ReLU(), 'tanh': torch.tanh, 'idd': lambda x:x}
        act  = acts[params.act]

        self.gnn_layers = []
        for i in range(self.n_layer):
            i_n_node_topk = self.n_node_topk if 'int' in str(type(self.n_node_topk)) else self.n_node_topk[i]
            self.gnn_layers.append(GNNLayer(self.hidden_dim, self.hidden_dim, self.attn_dim, self.n_rel, self.n_ent, \
                                            n_node_topk=i_n_node_topk, n_edge_topk=self.n_edge_topk, tau=params.tau, act=act))

        self.gnn_layers = nn.ModuleList(self.gnn_layers)       

        self.gate    = nn.GRU(self.hidden_dim, self.hidden_dim)
        
        self.fusion_img = params.fusion_img
        self.fusion_text = params.fusion_text
        self.img_feature_nameflie = params.img_feature_nameflie
        self.data_path = params.data_path
        self.device = params.device
        
        self.fusion_str = params.fusion_str
        
        self.temp = params.scale
        self.alpha = params.alpha
        self.fusion_ways = params.fusion_ways  
        
    
        self.gatefusion = True
        if self.gatefusion == True:
            self.img_liner_hidden = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.text_liner_hidden = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.img_text_hidden_sigmoid = nn.Linear(self.hidden_dim*2, 1, bias=False)
            
            self.str_liner_hidden = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.mul_str_hidden_sigmoid = nn.Linear(self.hidden_dim*2, 1, bias=False)
            
            self.gatefusion_tanh = nn.Tanh()
            self.gatefusion_sigmoid = nn.Sigmoid()

        if self.fusion_ways != 0:
            self.linear_rel1 = nn.Linear(in_features=self.hidden_dim, out_features=self.hidden_dim*self.hidden_dim, bias=True) #img
            self.linear_rel2 = nn.Linear(in_features=self.hidden_dim, out_features=self.hidden_dim*self.hidden_dim, bias=True) #text
        else:
            self.linear_str_img_fusion0 = nn.Linear(in_features=self.hidden_dim + self.hidden_dim, out_features=self.hidden_dim, bias=True)
            self.linear_str_text_fusion0 = nn.Linear(in_features=self.hidden_dim + self.hidden_dim, out_features=self.hidden_dim, bias=True)
        self.fusion_str = False 
        if self.fusion_str:
            self.linear_str_fusion0 = nn.Linear(in_features=self.hidden_dim + self.hidden_dim, out_features=self.hidden_dim, bias=True)
            self.str_facotr = self.get_param([self.rank, self.hidden_dim+1, self.hidden_dim])
        
        self.relu = nn.LeakyReLU(0.1)
        if self.fusion_img:
            self.img_dimension = 1000
            img_feature_path = os.path.join(self.data_path, self.img_feature_nameflie)
            self.img_info = pickle.load(open(img_feature_path, 'rb'))  
            self.img_vec = torch.from_numpy(self.img_info).float().cuda()
            self.img_vec = self.img_vec.squeeze(1)
            self.img_post_mats = nn.Parameter(torch.Tensor(self.img_dimension, self.hidden_dim), requires_grad=True)
            nn.init.xavier_uniform(self.img_post_mats)
            self.img_rel_embeddings = nn.Embedding(2*self.n_rel+1, self.hidden_dim, sparse=True)          
            self.img_facotr = self.get_param([self.rank, self.hidden_dim+1, self.hidden_dim])
        if self.fusion_text:
            self.text_dimension = 768
            text_feature_path = os.path.join(self.data_path, 'text_feature.pickle')
            self.text_info = pickle.load(open(text_feature_path, 'rb'))   ####################################
            self.text_vec = torch.from_numpy(self.text_info).float().cuda()
            self.text_post_mats = nn.Parameter(torch.Tensor(self.text_dimension, self.hidden_dim), requires_grad=True)
            nn.init.xavier_uniform(self.text_post_mats)
            self.text_rel_embeddings = nn.Embedding(2*self.n_rel+1, self.hidden_dim, sparse=True)
            self.text_facotr = self.get_param([self.rank, self.hidden_dim+1, self.hidden_dim])

    def loss_bce(self, pred, true_label):
        return self.bceloss(pred, true_label)
    
    def get_param(self, shape):
         param = nn.Parameter(torch.Tensor(*shape))
         nn.init.xavier_normal_(param, gain=nn.init.calculate_gain('relu'))
         return param
    
    
    def updateTopkNums(self, topk_list):
        assert len(topk_list) == self.n_layer
        for idx in range(self.n_layer):
            self.gnn_layers[idx].n_node_topk = topk_list[idx]

    def fixSamplingWeight(self):
        def freeze(m):
            m.requires_grad=False
        for i in range(self.n_layer):
            self.gnn_layers[i].W_samp.apply(freeze)

    def concat(self, e1_embed, rel_embed):
        e1_embed	= e1_embed.view(-1, 1, self.hidden_dim)
        rel_embed	= rel_embed.view(-1, 1, self.hidden_dim)
        stack_inp	= torch.cat([e1_embed, rel_embed], 1)
        
        stack_inp	= torch.transpose(stack_inp, 2, 1).reshape((-1, 1, 2*self.k_w, self.k_h))   
        return stack_inp




    def forward(self, subs, rels, mode='train'):
        n      = len(subs)                                                          
        q_sub  = torch.LongTensor(subs).cuda()                                            
        q_rel  = torch.LongTensor(rels).cuda()                                            
        nodes  = torch.cat([torch.arange(n).unsqueeze(1).cuda(), q_sub.unsqueeze(1)], 1)  
        queryrelation_emb = self.rela_embed(q_rel)      
        
        
       if self.fusion_img:
            img_embeddings = self.img_vec.mm(self.img_post_mats)
            
            if self.alpha == 1:
                str_img_embeddings = img_embeddings  
            else:
                str_img_embeddings = (1 - self.alpha) * self.entity_embed.weight + self.alpha * img_embeddings
                str_img_embeddings /= self.temp
                
        if self.fusion_text:
            text_embeddings = self.text_vec.mm(self.text_post_mats)
            if self.alpha == 1:
                str_text_embeddings = text_embeddings   
            else:
                str_text_embeddings = (1 - self.alpha) * self.entity_embed.weight + self.alpha * text_embeddings
                str_text_embeddings /= self.temp

       
        if self.fusion_ways != 0:
            
            cross_mat = torch.matmul(str_img_embeddings.unsqueeze(2),str_text_embeddings.unsqueeze(1))  # e x 64 x 64
            num_entity_s = cross_mat.size(0)
            
            rel_guided_img = torch.sigmoid(self.linear_rel1(queryrelation_emb)).view(n,self.hidden_dim,self.hidden_dim) 
            rel_guided_img = torch.mul(rel_guided_img.unsqueeze(1).expand(-1,num_entity_s,-1,-1),cross_mat)  
            img_att_rel_guided = torch.matmul(rel_guided_img, str_img_embeddings.unsqueeze(2)) 
            img_final = img_att_rel_guided.squeeze(3)      
            
            rel_guided_text = torch.sigmoid(self.linear_rel2(queryrelation_emb)).view(n,self.hidden_dim,self.hidden_dim)
            rel_guided_text = torch.mul(rel_guided_text.unsqueeze(1).expand(-1,num_entity_s,-1,-1),cross_mat)  
            text_att_rel_guided = torch.matmul(rel_guided_text,str_text_embeddings.unsqueeze(2))  
            text_final = text_att_rel_guided.squeeze(3) 
            
            if self.fusion_str:
                str_fusion_rel = queryrelation_emb.unsqueeze(1).expand(-1,num_entity_s,-1)  ##  B x Entity x dim
                str_fusion_ent = self.entity_embed(torch.arange(start=0, end=self.n_ent).cuda())   # B x Entity x dim 
                str_fusion_ent = str_fusion_ent.unsqueeze(0).expand(n, -1, -1)
                
                str_fusion_att = torch.cat([str_fusion_ent, str_fusion_rel], dim=2) 
                str_fusion_att = self.relu(self.linear_str_fusion0(str_fusion_att))     
                str_fusion_att = torch.sigmoid(str_fusion_att) 
                str_final = torch.mul(str_fusion_ent, str_fusion_att)  
            else:
                str_final = self.entity_embed(torch.arange(start=0, end=self.n_ent).cuda()).unsqueeze(0).expand(n, -1, -1)
        else:
            num_entity_s = str_img_embeddings.size(0)
            query_fusion_rel = queryrelation_emb.unsqueeze(1).expand(-1,num_entity_s,-1)  
            
            str_img_embeddings = str_img_embeddings.unsqueeze(0).expand(n, -1, -1)  
            str_img_fusion_att = torch.cat([str_img_embeddings, query_fusion_rel], dim=2)
            str_img_fusion_att = self.relu(self.linear_str_img_fusion0(str_img_fusion_att))
            str_img_fusion_att = torch.sigmoid(str_img_fusion_att)
            img_final = torch.mul(str_img_embeddings, str_img_fusion_att) 
            

            str_text_embeddings = str_text_embeddings.unsqueeze(0).expand(n, -1, -1)  
            str_text_fusion_att = torch.cat([str_text_embeddings, query_fusion_rel], dim=2)
            str_text_fusion_att = self.relu(self.linear_str_text_fusion0(str_text_fusion_att))
            str_text_fusion_att = torch.sigmoid(str_text_fusion_att)
            text_final = torch.mul(str_text_embeddings, str_text_fusion_att)
            

        
        str_fusion_ent = self.entity_embed(torch.arange(start=0, end=self.n_ent).cuda())   
        str_fusion_ent = str_fusion_ent.unsqueeze(0).expand(n, -1, -1)
        
        str_fusion_att = torch.cat([str_fusion_ent, query_fusion_rel], dim=2) 
        str_fusion_att = self.relu(self.linear_str_fusion0(str_fusion_att))    

        str_fusion_att = torch.sigmoid(str_fusion_att)
        str_final = torch.mul(str_fusion_ent, str_fusion_att)  

        
        if self.gatefusion == True:
            fusion_img = self.gatefusion_tanh(self.img_liner_hidden(img_final))
            fusion_text = self.gatefusion_tanh(self.text_liner_hidden(text_final))
            fusion_weight0 = self.gatefusion_sigmoid(self.img_text_hidden_sigmoid(torch.cat((img_final, text_final), dim=-1)))    
            fusion_img_text = fusion_weight0 * fusion_img + (1-fusion_weight0) * fusion_text
            
            fusion_str = self.gatefusion_tanh(self.str_liner_hidden(str_final))
            fusion_weight1 = self.gatefusion_sigmoid(self.mul_str_hidden_sigmoid(torch.cat((fusion_img_text, str_final), dim=-1)))   
            
            node_fused = fusion_weight1 * fusion_img_text + (1-fusion_weight1) * fusion_str

        hidden = torch.zeros(n, self.hidden_dim).cuda()
        for idx_b in range(n):
            hidden[idx_b] = node_fused[idx_b][q_sub[idx_b]]
        h0 = hidden.unsqueeze(0)
        for i in range(self.n_layer):
           nodes, edges, old_nodes_new_idx = self.loader.get_neighbors(nodes.data.cpu().numpy(), n, mode=mode)   
            n_node  = nodes.size(0)
            neighbors_nodes_embed = node_fused[nodes[:,0],nodes[:,1],:]
            h0 = neighbors_nodes_embed.unsqueeze(0).index_copy_(1, old_nodes_new_idx, h0)
            hidden, nodes, sampled_nodes_idx, head_nodes_scatter = self.gnn_layers[i](self.rela_embed, node_fused, i, q_sub, q_rel, hidden, edges, nodes, old_nodes_new_idx, n)
            h0          = h0[0, sampled_nodes_idx, :].unsqueeze(0)  
            hidden      = self.dropout(hidden)
            hidden, h0  = self.gate(hidden.unsqueeze(0), h0)   
            hidden      = hidden.squeeze(0)
            
            if i==0:
                head_nodes_scatter = self.dropout(head_nodes_scatter)
                head_scatter_embed, head_nodes_scatter  = self.gate(head_nodes_scatter.unsqueeze(0), h000) 

        stk_inp = self.concat(head_scatter_embed.squeeze(0), self.rela_embed(q_rel))  
        x   = self.bn0(stk_inp)
        x	= self.m_conv1(x)
        x	= self.bn1(x)
        x	= F.relu(x)
        x	= self.feature_drop(x)
        x	= x.view(-1, self.flat_sz)
        x	= self.fc(x)
        x	= self.hidden_drop(x)
        x	= self.bn2(x)
        x	= F.relu(x)     

            
        
        scores_conv = torch.zeros((hidden.size(0),1)).cuda()
        for batch_size in range(n):
            idx_current0 = torch.nonzero(nodes[:, 0]==batch_size, as_tuple=False).squeeze(1)[0]
            idx_current1 = torch.nonzero(nodes[:, 0]==batch_size, as_tuple=False).squeeze(1)[-1] + 1
            scor = torch.mm(x[batch_size,:].unsqueeze(0), hidden[idx_current0:idx_current1,:].transpose(1,0))
            scores_conv[idx_current0:idx_current1,0] = scor[0,:]
        
        scores_conv = scores_conv.squeeze(1)
        scores_all = torch.zeros((n, self.loader.n_ent)).cuda()
        scores_all[[nodes[:,0], nodes[:,1]]] = scores_conv

        return scores_all
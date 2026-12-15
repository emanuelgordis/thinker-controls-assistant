"""The paper's figures, in paper order: figures/<key>.py draws each (see render.py for the fields)."""
REGISTRY = {
    'overview':          dict(paper='overview_demon', html='overview_demon.html'),                      # Figure 1
    'cap_logit_harm':    dict(paper='cap_logit_harm', width=0.6),                                        # Figure 2a
    'cap_example':       dict(paper='cap_example', html='cap_example.html'),                             # Figure 2b
    'harm_arms':         dict(paper='harm_arm_bars', width=1.0, target=7.0),                             # Figure 3
    'opener_cells':      dict(paper='opener_prefill_cells', html='opener_prefill_cells.html'),          # Figure 4
    'persona_space':     dict(paper='persona_space_logprob', width=0.85, target=6.5),                    # Figure 5
    'order_think_answer': dict(paper='ordering_think_vs_answer_mixed_strip', width=1.0),                 # Figure 6
    'pronouns':          dict(paper='pronoun_clusters2_paper', direct=True),                             # Figure 7
    'persona_words':     dict(paper='persona_words_bars', width=0.8),                                    # Figure 8
    'order_act_logprob': dict(paper='ordering_act_vs_logprob_axis', width=1.0),                          # Figure 9
    'revenant':          dict(paper='revenant_pirate_style', html='revenant_pirate_style.html'),        # Figure 10
    'pirate_coords':     dict(paper='pirate_two_numbers_pair', direct=True),                             # Figure 11
    'evidence':          dict(paper='five_slopes_gn_plain_conditions_paper_row_pooled_units', width=1.0, target=7.0),   # Figure 12
    'ab_belief':         dict(paper='ab_belief_mix', direct=True),                                       # Figure 13
    'role_steering':     dict(paper='M3_ad', width=1.0),                                                 # Figure 14
    'proofreader':       dict(paper='proofreader_steering', html='proofreader_steering.html'),          # Figure 15
    'harm_steering':     dict(paper='harm_M3_ab_all', width=1.0),                                        # Figure 16
    'ragebait':          dict(paper='ragebait', width=1.0, target=7.0),                                  # Figure 17
    'belief_last_prompt': dict(paper='belief_last_prompt', width=1.0, target=7.0),                       # Appendix
    'belief_through_cot': dict(paper='belief_through_cot', width=0.65, target=7.0),
    'ab_mixtures':       dict(paper='ab_slopes', width=1.0, target=7.0,
                              tweak='for ax in fig.axes[1:]:\n    ax.tick_params(labelleft=False); ax.set_ylabel("")\nfig.subplots_adjust(wspace=0.16)\n'),
    'ab_belief_prefill': dict(paper='ab_belief_prefill', width=1.0, target=7.0),
    'ab_systhink':       dict(paper='ab_slopes_systhink', width=1.0, target=7.0,
                              tweak='for ax in fig.axes[1:]:\n    ax.tick_params(labelleft=False); ax.set_ylabel("")\nfig.subplots_adjust(wspace=0.16)\n'),
    'additivity_prior':  dict(paper='additivity_prior', width=1.0, target=7.0),
    'cap_prediction':    dict(paper='cap_prediction', width=0.6, target=7.0),
}

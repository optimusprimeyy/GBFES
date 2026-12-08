function kersim=frfs_sim(a,x,var_x)
        kersim=max(min((x-a+var_x)/var_x,(a-x+var_x)/var_x),0);    
end
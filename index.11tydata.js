// The module.exports object at the bottom is the data that powers the index.njk
// template file. When you start seeing {% %} and {{ }}, these are referring to
// objects in this file.
//
// This file is a JavaScript file that runs when the site is generated, which
// lets us flexibly prepare the data and simplifies the template.

// These are my frequent collaborators, so let's use some variables:
const me = "Pratyush Das";

// authorList generates the HTML for the author list from a JS array
function authorList(authors) {
    var list = [];
    authors.forEach((name, i) => {
        if (name == me) {
            name = '<span class="self-author">' + name + "</span>";
        }
        if (i == authors.length - 1) {
            list.push("and " + name);
        } else {
            list.push(name);
        }
    });
    return list.join(", ");
}

module.exports = {
    news:[
        {
            title: "Became a PhD candidate.",
            date: "12-02-2026",
        },
        {
            title: "Presented a poster about SABLE at <a href=\"https://2026.mwpls.org/\">MWPLS 2026</a>.",
            date: "11-06-2026",
        },
        {
            title: "Our paper on SABLE was <s>conditionally</s> accepted to CGO 2027.",
            date: "08-04-2026",
        },
        {
            title: "I will be interning at Google in summer 2026.",
            date: "02-26-2026",
        },
        {
            title: "Presenting poster about SABLE at <a href=\"https://pl.cs.uchicago.edu/PLSummit/2024/\">MWPLS 2024</a>.",
            date: "10-28-2024",
        },
        {
            title: "Took over as a student co-ordinator of the Purdue Programming Languages group.",
            date: "08-29-2024",
        },
        {
            title: "Our paper on specializing distributed storage accesses was accepted to GPCE 2024.",
            date: "08-15-2024",
        },
        {
            title: "I will be interning at Apple in summer 2023.",
            date: "12-24-2022",
        },
        {
            title: "Our paper DiSh was accepted to NSDI 2023.",
            date: "12-09-2022",
        },
        {
            title: "Will be giving a talk at the LLVM Developers' Meeting 2022 about Enzyme.",
            date: "11-07-2021",
        },
        {
            title: "Awkward Array is on the front page of Hacker News!",
            date: "12-16-2021",
        },
        {
            title: "Will start my PhD at Purdue University in Fall 2021.",
            date: "04-04-2021",
        }
    ],
    publications: [
        {
            title: "Bring Your Own Formats and Kernels: Composable Abstractions for Sparse Matrix Computation",
            link: "https://arxiv.org/abs/2407.00829",
            authors: authorList([
                me,
                "Amirhossein Basareh",
                "Artem Pelenitsyn",
                "Kirshanthan Sundararajah",
                "Milind Kulkarni",
                "Ben Delaware",
            ]),
            conference: "IEEE/ACM International Symposium on Code Generation and Optimization (CGO, 2027)",
        },
        {
            title: "Specializing Data Access in a Distributed File System (Generative Pearl)",
            link: "https://www.cs.purdue.edu/homes/rompf/papers/das-gpce24.pdf",
            authors: authorList([
                me,
                "Anxhelo Xhebraj",
                "Tiark Rompf",
            ]),
            conference: "23rd ACM SIGPLAN International Conference on Generative Programming: Concepts and Experiences (GPCE,2024)",
        },
        {
            title: "DiSh: Dynamic Shell-Script Distribution",
            link: "https://www.usenix.org/system/files/nsdi23-mustafa.pdf",
            authors: authorList([
                "Tammam Mustafa",
                "Konstantinos Kallas",
                me,
                "Nikos Vasilakis",
            ]),
            conference: "20th USENIX Symposium on Networked Systems Design and Implementation (NSDI, 2023)",
        },
        {
            title: "AwkwardForth: accelerating Uproot with an internal DSL",
            link: "https://www.epj-conferences.org/articles/epjconf/abs/2021/05/epjconf_chep2021_03002/epjconf_chep2021_03002.html",
            authors: authorList([
                "Jim Pivarski",
                "Ianna Osborne",
                me,
                "David Lange",
                "Peter Elmer",
            ]),
            conference: "25th International Conference on Computing in High-Energy and Nuclear Physics (vCHEP, 2021)",
        },
        {
            title: "Awkward Array: JSON-like data, NumPy-like idioms",
            link: "http://conference.scipy.org/proceedings/scipy2020/jim_pivarski.html",
            authors: authorList([
                "Jim Pivarski",
                "Ianna Osborne",
                me,
                "Anish Biswas",
                "Peter Elmer",
            ]),
            conference: "19th Python in Science Conference (SciPy USA, 2020)",
        },
        {
            title: "The Scikit HEP Project overview and prospects",
            link: "https://www.epj-conferences.org/articles/epjconf/abs/2020/21/epjconf_chep2020_06028/epjconf_chep2020_06028.html",
            authors: authorList([
                "Eduardo Rodrigues",
                "Benjamin Krikler",
                "Chris Burr",
                "Dmitri Smirnov",
                "Hans Dembinski",
                "Henry Schreiner",
                "Jaydeep Nandi",
                "Jim Pivarski",
                "Matthew Feickert",
                "Matthieu Marinangeli",
                "Nick Smith",
                me,
            ]),
            conference: "24th International Conference on Computing in High-Energy and Nuclear Physics (CHEP 2019)",
        },
    ],
    drafts: [,
    ],
    talks: [{
            title: "Staging Blocked Evaluation of Sparse Matrix Computations",
            link: "https://purduepl.github.io/seminars/2026/2026-4-16-seminar",
            location: "PurPL Seminar, 2026",
        },
        {
            title: "Specializing Data Access in a Distributed File System (Generative Pearl)",
            link: "https://www.youtube.com/watch?v=YeWCPRXWIuA",
            location: "GPCE, 2024",
        },
        {
            title: "GSoC Experience - Enzyme",
            link: "https://youtu.be/mxI9fYbpndI",
            location: "LLVM Developers' Meeting, 2021",
        },
        {
            title: "Python in High Energy Physics",
            link: "https://youtu.be/jClVsR6XfdI",
            location: "PyCon USA, 2020",
        },
        {
            title: "Language Transformations for the Awkward Array library",
            link: "https://www.youtube.com/watch?v=yjlzO5oXb1w&list=PL-VTGB5hKxueocuuMS8ky9roL_QDqFX7m&index=2",
            location: "IRIS-HEP Fellow Presentations, 2020",
        },
        {
            title: "CUDA backend for the Awkward Array project",
            link: "https://drive.google.com/file/d/1AdNgteVH2gaUE3SKybeIXGUyqWlXoJJ9/view?usp=sharing",
            location: "Princeton University Liberty Research Group, 2020",
        },
        {
            title: "Python in High Energy Physics",
            link: "https://static.fossee.in/scipy2019/SciPyTalks/SciPyIndia2019_S008_Python_in_High_Energy_Physics_20191130.mp4",
            location: "SciPy India, 2019",
        },
        {
            title: "Writing files with uproot",
            link: "https://indico.cern.ch/event/833895/contributions/3577892/attachments/1927752/3191883/uproot-pyhep.pdf",
            location: "PyHEP, 2019",
        },
        {
            title: "Writing TTrees with uproot",
            link: "https://indico.cern.ch/event/840667/contributions/3527109/attachments/1908764/3153297/uproot-irisfellow-final.pdf",
            location: "IRIS-HEP: Summer student project presentations, 2019",
        },
        {
            title: "Writing files with uproot",
            link: "https://indico.cern.ch/event/697389/contributions/3102807/attachments/1713054/2762448/Writing_files_with_uproot.pdf",
            location: "ROOT Users' Workshop, 2018",
        },
        {
            title: "Writing files with uproot",
            link: "https://indico.cern.ch/event/754335/contributions/3166239/attachments/1734208/2804184/Writing_files_with_uproot_-_DIANA_HEP.pdf",
            location: "DIANA-HEP: Updates on ROOT I/O, 2018",
        },
        {
            title: "Separation of Concerns - ROOT4J and Spark-Root",
            link: "https://indico.cern.ch/event/658754/contributions/2685907/attachments/1506368/2347492/Refactoring_code_from_spark-root_to_root4j.pdf",
            location: "CMS Big Data Science Meeting, 2017",
        },
    ],
    misc: [
        {
            title: "Preparing the Large Hadron Collider for a Data Deluge",
            link: "https://iris-hep.org/2020/05/07/bei-wang-rse.html"
        },
        {
            title: "Princeton leads efforts to develop national data training framework for high energy physics",
            link: "https://www.princeton.edu/news/2019/08/19/princeton-leads-efforts-develop-national-data-training-framework-high-energy"
        },
        // Add more links here as needed
    ],
};
